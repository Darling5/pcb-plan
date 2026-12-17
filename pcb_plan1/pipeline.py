"""End-to-end case runner: PNG -> perception -> topology -> official JSON.

The default baseline is fully local. An explicitly supplied pin-name reviewer
may adjudicate bounded vendor/OCR conflicts. The bridge accounts for those
calls in the runner document; geometry and topology remain image-derived.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from .io_utils import load_json, require, finite
from .ocr import make_ocr, bind_component_text
from .segment import MorphDetector
from .topology import build_graph
from .vision import TemplateDetector, extract_wires, read_rgb, draw_overlay

CONFIG_SCHEMA = "plan1-config-v1"


def load_config(path):
    path = Path(path).resolve()
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as error:      # pragma: no cover - optional dependency
            raise ValueError("读取 YAML 配置需要 PyYAML；请改用 JSON 或安装 pyyaml") from error
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    else:
        config = load_json(path)
    require(isinstance(config, dict), "配置必须为 object")
    require(config.get("schema", CONFIG_SCHEMA) == CONFIG_SCHEMA,
            f"配置 schema 必须为 {CONFIG_SCHEMA}")
    return config, path.parent


def build_detector(config, config_dir):
    """Build the configured detector, or ``None``.

    Two kinds exist and they differ in *when* they see the OCR output. A template
    detector matches raster glyphs and is therefore text-blind; ``MorphDetector``
    is anchored *by* the designator text, because the designator is the identity
    key in the official ``eval_components`` and a symbol whose designator cannot
    be read is worth nothing. ``consumes_text`` tells ``run_case`` which is which.
    """
    settings = config.get("detector", {}) or {}
    kind = settings.get("type", "none")
    if kind == "none":
        return None, [{"type": "no_detector_configured",
                       "note": "未配置器件库；本次运行不产生任何器件或引脚"}]
    require(kind in ("template", "morph"), f"不支持的 detector.type: {kind}")
    if kind == "template":
        library = settings.get("library")
        require(isinstance(library, str) and library, "template 检测器需要 detector.library")
        detect = TemplateDetector((Path(config_dir) / library).resolve(),
                                  threshold=settings.get("threshold", 0.90),
                                  max_detections=settings.get("max_detections", 500))
        return detect, []
    library = settings.get("part_library")
    if library:
        # A leading ~ or / means "wherever it lives"; anything else is relative to
        # the config file. Path("/a") / "/b" is "/b", but Path("c") / "~x" is not
        # expanded, so the two cases must be split explicitly.
        library = Path(library).expanduser()
        library = library if library.is_absolute() else (Path(config_dir) / library)
        require(library.is_file(), f"找不到器件库: {library}")
    else:
        library = None
    morph_settings = dict(settings.get("settings") or {})
    if ((config.get("output_refinement", {}) or {}).get("led_cluster_boxes", False) or
            (config.get("pin_recovery", {}) or {}).get("owned_led_contacts", False)):
        morph_settings["retain_led_cluster_evidence"] = True
    detect = MorphDetector(morph_settings, part_library=library)
    return detect, []


def _select_component_detections(detections):
    """Keep emission identities coherent while retaining rejected graphic obstacles."""
    selected, geometry_only, warnings, seen = [], [], [], set()
    for index, item in enumerate(detections, 1):
        designator = item.get('designator') or f'UNRESOLVED_{index:04d}'
        if designator in seen:
            obstacle = {'bbox': list(item['bbox']), 'type': item['type']}
            if item.get('parallel_led_recovered'):
                obstacle['parallel_led_recovered'] = True
            if 'wire_bbox' in item:
                obstacle['wire_bbox'] = (None if item['wire_bbox'] is None else list(item['wire_bbox']))
            geometry_only.append(obstacle)
            warnings.append(dict(type='duplicate_runtime_designator', designator=designator,
                                 action='kept_first_later_geometry_only'))
            continue
        seen.add(designator)
        selected.append(item if item.get('designator') else dict(item, designator=designator))
    return selected, geometry_only, warnings


def _component_entries(detections):
    """designator -> component object. Unresolved designators keep a stable fallback id."""
    components, pins, warnings = {}, {}, []
    for index, item in enumerate(detections, 1):
        designator = item.get("designator") or f"UNRESOLVED_{index:04d}"
        if designator in components:
            warnings.append({"type": "duplicate_runtime_designator", "designator": designator,
                             "action": "kept_first_later_dropped"})
            continue
        components[designator] = {
            "type": item["type"], "name": item.get("name"), "value": item.get("value"),
            "bbox": [float(v) for v in item["bbox"]],
        }
        group = {}
        for pin in item.get("pins", []):
            key = "pin_" + str(pin["number"])
            if key in group:
                warnings.append({"type": "duplicate_template_pin", "designator": designator,
                                 "pin": key, "action": "kept_first"})
                continue
            entry = {"pinname": str(pin.get("name", "")),
                     "point": {"x": float(pin["point"][0]), "y": float(pin["point"][1])}}
            if pin.get("direction") is not None:
                entry["direction"] = [float(pin["direction"][0]), float(pin["direction"][1])]
            group[key] = entry
        if group:
            pins[designator] = group
    return components, pins, warnings


def _rescale_passive_pins(detections):
    """Use detected resistor lead spans to calibrate short synthetic passive pins."""
    def span(item):
        pins = item.get("pins", [])
        if len(pins) != 2:
            return None
        return math.dist(pins[0]["point"], pins[1]["point"])

    measured = [length for item in detections if item["type"] == "r"
                if (length := span(item)) is not None and 65 <= length <= 125]
    if len(measured) < 2:
        return
    target = statistics.median(measured)
    if target < 90:
        return
    for item in detections:
        if item["type"] not in {"c", "l", "d", "led"} or item.get("visible_passive_pins"):
            continue
        length = span(item)
        if length is None or not 30 <= length <= 50:
            continue
        first, second = item["pins"]
        midpoint = [(a + b) / 2 for a, b in zip(first["point"], second["point"])]
        ratio = target / length
        for pin in (first, second):
            pin["point"] = [centre + (value - centre) * ratio
                            for centre, value in zip(midpoint, pin["point"])]


def _calibrate_capacitor_pins(detections, rgb):
    from .capacitor_geometry import assign_capacitor_plates, find_capacitor_plates
    from .segment import synthesize_passive_pins

    for item, plate in assign_capacitor_plates(detections, find_capacitor_plates(rgb)):
        length = (plate["bbox"][2] - plate["bbox"][0]
                  if plate["orientation"] == "v" else
                  plate["bbox"][3] - plate["bbox"][1])
        if (item.get("visible_passive_pins") or item["type"] != "c" or item["orientation"] != plate["orientation"] or
                not 30 <= length < 40 or
                math.dist(item["centre"], plate["centre"]) > 10):
            continue
        item["pins"] = synthesize_passive_pins(item["centre"], item["orientation"],
                                                "c", offset=1.2 * length)


def run_case(image_path, config, config_dir, detector, ocr, size=None, pin_name_review=None):
    led_settings=((config.get('detector',{}) or {}).get('settings',{}) or {})
    image_leds=led_settings.get('template_led_recovery',False)
    if type(image_leds) is not bool:raise ValueError('Template LED recovery requires boolean opt-in')
    if image_leds and (not isinstance(led_settings.get('shape_template_bank'),str) or
                      not isinstance(led_settings.get('shape_template_sha256'),str)):
        raise ValueError('Template LED recovery requires a pinned descriptor bank')
    joint_captions=(config.get('model_recovery',{}) or {}).get('joint_caption_roles',False)
    if type(joint_captions) is not bool:
        raise ValueError('Joint caption roles require boolean opt-in')
    contextual_zero_ohm=(config.get('detector',{}).get('settings',{}) or {}).get('contextual_zero_ohm_values',False)
    if type(contextual_zero_ohm) is not bool:
        raise ValueError('Contextual zero-ohm values require boolean opt-in')
    zero_ohm_measured_body=led_settings.get('contextual_zero_ohm_measured_body_ownership',False)
    if type(zero_ohm_measured_body) is not bool or zero_ohm_measured_body and not contextual_zero_ohm:
        raise ValueError('Measured zero-ohm value fields require boolean mode and contextual zero-ohm values')
    circular_devices=led_settings.get('source_circular_devices',False)
    if type(circular_devices) is not bool:
        raise ValueError('Source circular device recovery requires boolean opt-in')
    source_short_paths=(config.get('wires',{}) or {}).get('source_terminal_short_paths',False)
    if type(source_short_paths) is not bool or source_short_paths and not circular_devices:
        raise ValueError('Source terminal short paths require boolean mode and source circular device evidence')
    circular_category_facts=circular_terminal_facts=None
    if circular_devices:
        from .part_category_facts import load_category_facts
        from .source_circular_devices import load_terminal_facts
        def circular_fact_path(key):
            value=led_settings.get(key)
            if not isinstance(value,str) or not value:
                raise ValueError('Source circular recovery requires pinned '+key)
            path=Path(value)
            return path if path.is_absolute() else Path(config_dir)/path
        circular_category_facts=load_category_facts(circular_fact_path('source_part_categories'),
            led_settings.get('source_part_categories_sha256'))
        circular_terminal_facts=load_terminal_facts(circular_fact_path('source_terminal_facts'),
            led_settings.get('source_terminal_facts_sha256'))
    connector_caption_roles=(config.get('model_recovery',{}) or {}).get('connector_caption_roles',False)
    if type(connector_caption_roles) is not bool or connector_caption_roles and not joint_captions:
        raise ValueError('Connector caption roles require boolean mode and joint caption roles')
    physical_units = (config.get('output_refinement', {}) or {}).get('physical_unit_identity', False)
    if type(physical_units) is not bool:
        raise ValueError('Physical unit identity requires boolean mode')
    connector_anchors = (config.get('pin_recovery', {}) or {}).get('rectangular_connector_anchors', False)
    if type(connector_anchors) is not bool:
        raise ValueError('Rectangular connector anchors require boolean mode')
    descriptive_connectors=(config.get('pin_recovery',{}) or {}).get('descriptive_connector_models',False)
    if type(descriptive_connectors) is not bool or descriptive_connectors and not connector_anchors:
        raise ValueError('Descriptive connector models require boolean mode and rectangular anchors')
    slender_connectors=(config.get('pin_recovery',{}) or {}).get('slender_connector_anchors',False)
    if type(slender_connectors) is not bool or slender_connectors and not connector_anchors:
        raise ValueError('Slender connector anchors require boolean mode and rectangular anchors')
    measured_connector_captions=(config.get('pin_recovery',{}) or {}).get('measured_connector_captions',False)
    if type(measured_connector_captions) is not bool or measured_connector_captions and not slender_connectors:
        raise ValueError('Measured connector captions require boolean mode and slender connector anchors')
    observed_numbers=(config.get('model_recovery',{}) or {}).get('observed_pin_number_review',False)
    if type(observed_numbers) is not bool:
        raise ValueError('Observed pin number review requires boolean mode')
    measured_terminal_ids=(config.get('model_recovery',{}) or {}).get('measured_terminal_identity',False)
    if type(measured_terminal_ids) is not bool:
        raise ValueError('Measured terminal identity requires boolean opt-in')
    measured_terminal_names=(config.get('model_recovery',{}) or {}).get('measured_terminal_names',False)
    if type(measured_terminal_names) is not bool or measured_terminal_names and not measured_terminal_ids:
        raise ValueError('Measured terminal names require boolean mode and measured identity review')
    from .runtime_api_contracts import validate_enabled_runtime_apis
    indexed_pin_names=(config.get('model_recovery',{}) or {}).get('indexed_pin_name_semantics',False)
    if type(indexed_pin_names) is not bool:
        raise ValueError('Indexed pin-name semantics requires boolean opt-in')
    measured_testpoints=(config.get('pin_recovery',{}) or {}).get('measured_testpoint_ownership',False)
    if type(measured_testpoints) is not bool or (measured_testpoints and
            (config.get('ocr',{}) or {}).get('small_reference_words') is not True):
        raise ValueError('Measured testpoint ownership requires boolean mode and measured small reference words')
    model_only_frames=(config.get('pin_recovery',{}) or {}).get('source_model_only_frames',False)
    if type(model_only_frames) is not bool or (model_only_frames and
            (config.get('pin_recovery',{}) or {}).get('measured_terminal_banks') is not True):
        raise ValueError('Model-only source frames require boolean mode and measured terminal banks')
    runtime_api_contracts=validate_enabled_runtime_apis(config)
    marked_power_singletons = (config.get('output_refinement', {}) or {}).get(
        'marked_power_singletons', False)
    if type(marked_power_singletons) is not bool:
        raise ValueError('Marked power singleton review requires boolean opt-in')
    triangle_ics=(config.get('pin_recovery',{}) or {}).get('triangle_ics',False)
    triangle_library=(config.get('pin_recovery',{}) or {}).get('triangle_ic_library')
    if not isinstance(triangle_ics,bool) or triangle_ics and (not isinstance(triangle_library,str) or not triangle_library.strip()):
        raise ValueError('Triangle IC recovery requires boolean opt-in and an explicit library')
    split_diodes=(config.get('pin_recovery',{}) or {}).get('split_hollow_diodes',False)
    if not isinstance(split_diodes,bool):raise ValueError('Split hollow diode recovery must be boolean')
    split_hooks=(config.get('pin_recovery',{}) or {}).get('split_hollow_terminal_hooks',False)
    named_diode_library=(config.get('pin_recovery',{}) or {}).get('split_hollow_model_library')
    if not isinstance(split_hooks,bool) or split_hooks and not split_diodes:
        raise ValueError('Terminal hooks require boolean opt-in and split diode recovery')
    if named_diode_library is not None and (not isinstance(named_diode_library,str) or not named_diode_library.strip()):
        raise ValueError('Named diode library must be an explicit path')
    marked_caps=(config.get('pin_recovery',{}) or {}).get('marked_neutral_capacitors',False)
    if not isinstance(marked_caps,bool):raise ValueError('Marked neutral capacitor recovery must be boolean')
    plain_connectors=(config.get('pin_recovery',{}) or {}).get('plain_dualrow_connectors',False)
    if not isinstance(plain_connectors,bool):raise ValueError('Plain connector recovery must be boolean')
    aligned_connectors=(config.get('pin_recovery',{}) or {}).get('aligned_numbered_connectors',False)
    aligned_name_policy=(config.get('pin_recovery',{}) or {}).get('aligned_connector_pin_name_policy')
    if type(aligned_connectors) is not bool or (aligned_connectors and aligned_name_policy!='visible_number_unverified'):
        raise ValueError('Aligned connectors require boolean opt-in and explicit literal label policy')
    interior_connectors=(config.get('pin_recovery',{}) or {}).get('interior_dualrow_connectors',False)
    if type(interior_connectors) is not bool:
        raise ValueError('Interior connector recovery must be boolean')
    owned_conductor_mode=(config.get('wires',{}) or {}).get('owned_conductor_ink',False)
    if type(owned_conductor_mode) is not bool or (owned_conductor_mode and
            (not interior_connectors or (config.get('wires',{}) or {}).get('strategy') != 'strokes')):
        raise ValueError('Owned conductor ink requires boolean opt-in, interior connectors and strokes')
    observed_passive_mode=(config.get('pin_recovery',{}) or {}).get('observed_chromatic_passives',False)
    if type(observed_passive_mode) is not bool or (observed_passive_mode and not owned_conductor_mode):
        raise ValueError('Observed chromatic passives require boolean opt-in and owned conductor ink')
    independent_passives=(config.get('pin_recovery',{}) or {}).get('independent_observed_passives',False)
    require(isinstance(independent_passives,bool) and (not independent_passives or observed_passive_mode),
            'Independent passive observation requires boolean opt-in and observed passive mode')
    passive_evidence_only=(config.get('pin_recovery',{}) or {}).get('independent_passive_evidence_only',False)
    require(isinstance(passive_evidence_only,bool) and (not passive_evidence_only or independent_passives),
            'Independent passive evidence requires boolean opt-in and independent observation')
    pixel_output_mode=(config.get('topology_refinement',{}) or {}).get('pixel_branch_output',False)
    if type(pixel_output_mode) is not bool or (pixel_output_mode and not observed_passive_mode):
        raise ValueError('Pixel branch output requires boolean opt-in and observed passive contacts')
    observed_voltage_mode=(config.get('pin_recovery',{}) or {}).get('observed_prefix_voltages',False)
    if type(observed_voltage_mode) is not bool or (observed_voltage_mode and not pixel_output_mode):
        raise ValueError('Observed prefix voltages require boolean opt-in and pixel branch output')
    filled_ports_mode=(config.get('pin_recovery',{}) or {}).get('observed_filled_ports',False)
    if type(filled_ports_mode) is not bool or (filled_ports_mode and not pixel_output_mode):
        raise ValueError('Observed filled ports require boolean opt-in and pixel branch output')
    plain_library=(config.get('pin_recovery',{}) or {}).get('plain_dualrow_library')
    if plain_connectors and plain_library is not None and (not isinstance(plain_library,str) or not plain_library.strip()):
        raise ValueError('Plain connector library must be an explicit path')
    literal_grounds=(config.get('pin_recovery',{}) or {}).get('literal_triangle_grounds',False)
    if not isinstance(literal_grounds,bool):raise ValueError('Literal ground recovery must be boolean')
    lateral_arrow_labels=(config.get('pin_recovery',{}) or {}).get('lateral_arrow_labels',False)
    if type(lateral_arrow_labels) is not bool:raise ValueError('Lateral arrow labels require boolean opt-in')
    closed_connectors=(config.get('pin_recovery',{}) or {}).get('closed_dualrow_connectors',False)
    dualrow_library=(config.get('pin_recovery',{}) or {}).get('dualrow_library')
    if not isinstance(closed_connectors,bool) or closed_connectors and (not isinstance(dualrow_library,str) or not dualrow_library.strip()):
        raise ValueError('Closed connector recovery requires boolean opt-in and an explicit library')
    named_sockets=(config.get('pin_recovery',{}) or {}).get('named_socket_arrays',False)
    socket_library=(config.get('pin_recovery',{}) or {}).get('socket_library')
    if not isinstance(named_sockets,bool) or named_sockets and not isinstance(socket_library,str):
        raise ValueError('Named socket recovery requires boolean opt-in and an explicit reference library')
    verify_duplicate_references = (config.get('detector', {}).get('settings', {}) or {}).get(
        'verify_duplicate_references', False)
    if not isinstance(verify_duplicate_references, bool):
        raise ValueError('Duplicate reference review must be boolean')
    geometry_models = (config.get('pin_recovery', {}) or {}).get('geometry_modelled_boxes', False)
    geometry_diagnostics = (config.get('pin_recovery', {}) or {}).get('geometry_model_diagnostics', False)
    if not isinstance(geometry_diagnostics, bool) or geometry_diagnostics and not geometry_models:
        raise ValueError('Geometry model diagnostics requires geometry modelled boxes')
    measured_insets = (config.get('pin_recovery', {}) or {}).get('measured_name_insets', False)
    measured_pin_crop = (config.get('pin_recovery', {}) or {}).get('measured_pin_crop', False)
    lead_owned_words = (config.get('pin_recovery', {}) or {}).get('lead_owned_words', False)
    measured_word_rows = (config.get('pin_recovery', {}) or {}).get('measured_word_rows', False)
    require(type(measured_word_rows) is bool and (not measured_word_rows or lead_owned_words),
            'Measured word rows require boolean opt-in and lead-owned word recovery')
    if not isinstance(lead_owned_words, bool):
        raise ValueError('Lead-owned word mode must be boolean')
    single_terminal_frames=(config.get('pin_recovery',{}) or {}).get('single_terminal_frames',False)
    require(type(single_terminal_frames) is bool,'Single terminal frames require boolean opt-in')
    if not isinstance(measured_pin_crop, bool):
        raise ValueError('Measured pin crop setting must be boolean')
    if not isinstance(geometry_models, bool) or not isinstance(measured_insets, bool):
        raise ValueError('Geometry model and measured inset settings must be boolean')
    lateral_ic_references = (config.get('pin_recovery', {}) or {}).get('lateral_ic_references', False)
    isolated_pin_numbers = (config.get('pin_recovery', {}) or {}).get('isolated_pin_numbers', False)
    isolated_pin_recovery = (config.get('pin_recovery', {}) or {}).get('isolated_pin_recovery', False)
    context_number_review = (config.get('pin_recovery', {}) or {}).get('context_number_review', False)
    identity_consensus = (config.get('pin_recovery', {}) or {}).get('identity_consensus', False)
    repeated_name_bands = (config.get('pin_recovery', {}) or {}).get('repeated_name_bands', False)
    review_library_candidates = (config.get('pin_recovery', {}) or {}).get('review_library_candidates', False)
    local_box_references = ((config.get('detector', {}) or {}).get('settings', {}) or {}).get('local_box_references', False)
    if not isinstance(local_box_references, bool):
        raise ValueError('Local box references must be boolean')
    body_reference_ownership = ((config.get('detector', {}) or {}).get('settings', {}) or {}).get('body_reference_ownership', False)
    if (not isinstance(body_reference_ownership, bool) or body_reference_ownership and not local_box_references):
        raise ValueError('Body reference ownership requires local box references')
    owned_model_words = (config.get('model_recovery', {}) or {}).get('owned_word_consensus', False)
    if not isinstance(owned_model_words, bool) or owned_model_words and not body_reference_ownership:
        raise ValueError('Owned model words require body reference ownership')
    opposite_model_faces=(config.get('model_recovery',{}) or {}).get('opposite_faces',False)
    require(type(opposite_model_faces) is bool and (not opposite_model_faces or owned_model_words),
            'Opposite model faces require boolean opt-in and owned model words')
    vendor_settings=(config.get('pin_recovery',{}) or {}).get('vendor_pin_review',{})
    require(isinstance(vendor_settings,dict),'Vendor pin review settings must be an object')
    red_vendor_review=vendor_settings.get('red_measured_words',False)
    require(type(red_vendor_review) is bool and (not red_vendor_review or
            vendor_settings.get('enabled') is True and measured_word_rows and owned_model_words),
            'Red word review requires vendor review, measured words and model confirmation')
    complete_box_inventory = (config.get('pin_recovery', {}) or {}).get('complete_box_inventory', False)
    measured_capacitor_contacts = (config.get('pin_refinement', {}) or {}).get('measured_capacitor_contacts', False)
    if not isinstance(measured_capacitor_contacts, bool):
        raise ValueError('Measured capacitor contacts must be boolean')
    inventory_limit = (config.get('pin_recovery', {}) or {}).get('box_inventory_limit', 32)
    if not isinstance(complete_box_inventory, bool) or complete_box_inventory and not body_reference_ownership:
        raise ValueError('Complete box inventory requires body reference ownership')
    if not isinstance(inventory_limit, int) or isinstance(inventory_limit, bool) or not 1 <= inventory_limit <= 32:
        raise ValueError('Box inventory limit must be an integer from 1 to 32')
    large_bank_review = (config.get('pin_recovery', {}) or {}).get('large_bank_review', False)
    new_physical_pin_nets = (config.get('pin_recovery', {}) or {}).get('new_physical_pin_nets', False)
    new_pin_testpoint_branches = (config.get('pin_recovery', {}) or {}).get('new_pin_testpoint_branches', False)
    if not isinstance(new_pin_testpoint_branches, bool) or new_pin_testpoint_branches and not new_physical_pin_nets:
        raise ValueError('new_pin_testpoint_branches requires a boolean and new_physical_pin_nets')
    if not isinstance(new_physical_pin_nets, bool) or new_physical_pin_nets and not large_bank_review:
        raise ValueError('new_physical_pin_nets requires a boolean and large_bank_review')
    if not isinstance(large_bank_review, bool) or large_bank_review and not complete_box_inventory:
        raise ValueError('Large bank review requires complete box inventory')
    short_green_leads = (config.get('topology_refinement', {}) or {}).get('owned_short_green_leads', False)
    if not isinstance(short_green_leads, bool):
        raise ValueError('Owned short green leads must be boolean')
    local_triangle_references = (config.get('detector', {}).get('settings', {}) or {}).get(
        'local_triangle_references', False)
    if (not isinstance(local_triangle_references, bool) or
            local_triangle_references and not local_box_references):
        raise ValueError('Local triangle references require boolean local box reference mode')
    gray_label_links = (config.get('topology_refinement', {}) or {}).get('gray_label_links', False)
    bare_label_links = (config.get('topology_refinement', {}) or {}).get('bare_label_links', False)
    if not isinstance(bare_label_links, bool):
        raise ValueError('Bare label links must be boolean')
    traced_labels=(config.get('topology_refinement',{}) or {}).get('traced_wire_labels',False)
    require(type(traced_labels) is bool and (not traced_labels or bare_label_links),
            'Traced wire labels require boolean opt-in and bare label scope')
    crop_boundary_guard = (config.get('pin_recovery', {}) or {}).get('crop_boundary_guard', False)
    if not isinstance(crop_boundary_guard, bool):
        raise ValueError('Crop boundary guard must be boolean')
    if not isinstance(gray_label_links, bool):
        raise ValueError('Gray label links must be boolean')
    measured_gray_ports=(config.get('topology_refinement',{}) or {}).get('measured_gray_ports',False)
    require(type(measured_gray_ports) is bool and (not measured_gray_ports or gray_label_links),
            'Measured gray ports require gray label links')
    if not isinstance(review_library_candidates, bool):
        raise ValueError('Library candidate review must be boolean')
    if not isinstance(repeated_name_bands, bool):
        raise ValueError('Repeated name bands must be boolean')
    if not isinstance(identity_consensus, bool):
        raise ValueError('Identity consensus must be boolean')
    if not isinstance(context_number_review, bool) or context_number_review and not isolated_pin_numbers:
        raise ValueError('Context number review requires isolated number review')
    if not isinstance(isolated_pin_recovery, bool) or isolated_pin_recovery and not isolated_pin_numbers:
        raise ValueError('Isolated pin recovery requires boolean mode and isolated pin numbers')
    if not isinstance(isolated_pin_numbers, bool):
        raise ValueError('Isolated pin number setting must be boolean')
    if not isinstance(lateral_ic_references, bool):
        raise ValueError('Lateral IC reference setting must be boolean')
    """Return ``(official_output, perception, report)`` for one image."""
    triangle_rescan_enabled = (config.get("detector", {}).get("settings", {}) or {}).get("triangle_body_rescan", False)
    if not isinstance(triangle_rescan_enabled, bool):
        raise ValueError("triangle_body_rescan must be boolean")
    axial_barrier_enabled = (config.get("topology_refinement", {}) or {}).get("axial_body_barriers", False)
    if not isinstance(axial_barrier_enabled, bool):
        raise ValueError("axial_body_barriers must be boolean")
    unowned_barrier_enabled = (config.get('topology_refinement', {}) or {}).get('unowned_axial_body_barriers', False)
    if not isinstance(unowned_barrier_enabled, bool):
        raise ValueError('unowned_axial_body_barriers must be boolean')
    attached_port_enabled = (config.get("output_refinement", {}) or {}).get("attached_port_junctions", False)
    amber_ports_enabled = (config.get('output_refinement', {}) or {}).get('amber_ports', False)
    require(isinstance(amber_ports_enabled, bool), 'amber_ports must be boolean')
    require(not measured_gray_ports or amber_ports_enabled,
            'Measured gray ports require port emission')
    pin_context_enabled = (config.get('pin_recovery', {}) or {}).get('name_context_audit', False)
    pin_context_tables = (config.get('pin_recovery', {}) or {}).get('name_context_tables', [])
    require(type(pin_context_enabled) is bool and isinstance(pin_context_tables, list)
            and len(pin_context_tables) <= 64 and all(isinstance(t, dict) for t in pin_context_tables),
            'Pin name context audit requires a boolean and at most 64 table records')
    port_identifier_semantics = (config.get('output_refinement', {}) or {}).get('port_identifier_semantics', False)
    require(isinstance(port_identifier_semantics, bool) and
            (not port_identifier_semantics or amber_ports_enabled),
            'port_identifier_semantics requires a boolean and amber_ports')
    if not isinstance(attached_port_enabled, bool):
        raise ValueError("attached_port_junctions must be boolean")
    axial_terminals_enabled = (config.get("output_refinement", {}) or {}).get("axial_terminal_contacts", False)
    if not isinstance(axial_terminals_enabled, bool):
        raise ValueError("axial_terminal_contacts must be boolean")
    isolated_power_enabled = (config.get("output_refinement", {}) or {}).get("isolated_power_contacts", False)
    power_join_flare = (config.get("output_refinement", {}) or {}).get("power_bar_join_flare", False)
    power_arrow_bodies = (config.get("output_refinement", {}) or {}).get("power_arrow_bodies", False)
    missing_arrow_pins = (config.get("pin_refinement", {}) or {}).get("missing_arrow_power_pins", False)
    arrow_diagnostics = (config.get('pin_refinement', {}) or {}).get('arrow_power_diagnostics', False)
    prewire_arrow_pins = (config.get('pin_recovery', {}) or {}).get('prewire_arrow_power_pins', False)
    if not isinstance(prewire_arrow_pins, bool):
        raise ValueError('Prewire arrow power pin setting must be boolean')
    if not isinstance(arrow_diagnostics, bool) or arrow_diagnostics and not missing_arrow_pins:
        raise ValueError('Arrow power diagnostics requires missing arrow power pins')
    if not isinstance(missing_arrow_pins, bool):
        raise ValueError("Missing arrow power pins setting must be boolean")
    if not isinstance(power_arrow_bodies, bool):
        raise ValueError("Power arrow body setting must be boolean")
    if power_arrow_bodies and not isolated_power_enabled:
        raise ValueError("Power arrow bodies require isolated power contacts")
    if not isinstance(isolated_power_enabled, bool) or not isinstance(power_join_flare, bool):
        raise ValueError("Isolated power contact settings must be boolean")
    if power_join_flare and not isolated_power_enabled:
        raise ValueError("Power bar join flare requires isolated power contacts")
    small_reference_mode=(config.get('ocr',{}) or {}).get('small_reference_words',False)
    require(type(small_reference_mode) is bool,'Small reference words require boolean opt-in')
    resistor_numeric_literals=(config.get('ocr',{}) or {}).get('measured_resistor_numeric_literals',False)
    require(type(resistor_numeric_literals) is bool and (not resistor_numeric_literals or small_reference_mode),
            'Measured resistor numeric literals require small reference words and boolean opt-in')
    small_reference_rotations=(config.get('ocr',{}) or {}).get('small_reference_rotations',False)
    require(type(small_reference_rotations) is bool and
            (not small_reference_rotations or small_reference_mode),
            'Rotated small references require boolean opt-in and small reference mode')
    rgb = read_rgb(image_path)
    height, width = rgb.shape[:2]

    warnings = []
    if runtime_api_contracts:
        warnings.append(dict(type='runtime_api_contract_audit',contracts=runtime_api_contracts))
    texts = [] if ocr is None else ocr(rgb)
    source_resistor_bodies = (config.get("output_refinement") or {}).get("source_resistor_bodies") is True
    if source_resistor_bodies:
        source_resistor_texts = [dict(word, bbox=list(word["bbox"])) for word in texts]
    if small_reference_mode:
        from .small_reference_words import (propose_small_references,merge_reference_proposals,
                                           merge_oriented_reference_proposals)
        proposals,small_word_review=propose_small_references(rgb,getattr(ocr,'recognize_symbol_views',None),
            orientations=(0,90,270) if small_reference_rotations else (0,),horizontal_texts=texts)
        merge_words=merge_oriented_reference_proposals if small_reference_rotations else merge_reference_proposals
        texts,small_word_merge=merge_words(texts,proposals)
        warnings.append(dict(type='small_reference_word_audit',detail=small_word_review,merge=small_word_merge))
    span_review_enabled=(config.get('ocr',{}) or {}).get('review_conflicting_designator_spans',False)
    require(isinstance(span_review_enabled,bool), 'Designator span review must be boolean')
    span_conductor_guard=(config.get('ocr',{}) or {}).get('review_designator_conductor_guard',False)
    require(type(span_conductor_guard) is bool and (not span_conductor_guard or span_review_enabled),
            'Designator conductor guard requires boolean opt-in and span review')
    designator_span_review=None
    if span_review_enabled:
        from .designator_span_review import review_designator_spans
        texts,designator_span_review=review_designator_spans(
            texts,rgb,getattr(ocr,'recognize_symbol_views',None),conductor_guard=span_conductor_guard)

    if detector is None:
        detections = []
    elif getattr(detector, "consumes_text", False):
        # A designator-anchored detector needs the OCR output to exist at all, so
        # it is handed the text up front and does its own binding.
        detections = detector(rgb, texts)
    else:
        detections = detector(rgb)
        detections, bind_warnings = bind_component_text(detections, texts)
        warnings.extend(bind_warnings)

    source_model_names=(config.get('model_recovery',{}) or {}).get('source_nonmodel_name_repair',False)
    require(type(source_model_names) is bool,'Source non-model name repair requires boolean opt-in')
    if source_model_names:
        from .source_model_name_repair import repair_source_model_names
        detections,source_name_review=repair_source_model_names(
            detections,rgb,texts,getattr(ocr,'recognize_symbol_views',None))
        warnings.append(dict(type='source_nonmodel_name_repair_audit',detail=source_name_review))

    if measured_testpoints:
        from .measured_testpoint_ownership import merge_measured_testpoints
        detections,testpoint_review=merge_measured_testpoints(detections,rgb,small_word_review['accepted'])
        warnings.append(dict(type='measured_testpoint_ownership_audit',detail=testpoint_review))
    if image_leds:
        from .shape_template_bank import load_shape_bank
        from .image_led_recovery import recover_image_leds
        bank_path=Path(led_settings['shape_template_bank'])
        if not bank_path.is_absolute():bank_path=Path(config_dir)/bank_path
        bank=load_shape_bank(str(bank_path),led_settings['shape_template_sha256'])
        detections,led_recovery=recover_image_leds(detections,rgb,bank,
            (lambda jobs:[ocr._read(job) for job in jobs]) if callable(getattr(ocr,'_read',None)) else None)
        warnings.append(dict(type='template_led_recovery_audit',detail=led_recovery))

    if joint_captions:
        from .joint_caption_roles import recover_caption_roles
        detections,caption_review=recover_caption_roles(detections,rgb,texts,
            getattr(ocr,'recognize_symbol_views',None),known=getattr(detector,'part_number_lookup',()),
            connector_captions=connector_caption_roles)
        warnings.append(dict(type='joint_caption_roles_audit',detail=caption_review))

    achromatic_review=getattr(detector,'achromatic_ic_review',None)
    if achromatic_review is not None:
        warnings.append(dict(type='achromatic_ic_frame_audit',**achromatic_review))
    achromatic_local=(config.get('pin_recovery',{}) or {}).get('achromatic_ic_local_fields',False)
    require(type(achromatic_local) is bool,'Achromatic local fields require boolean opt-in')
    if achromatic_local:
        from .achromatic_ic_frames import review_owned_achromatic_fields
        reader=(lambda image,box,black:ocr.read_box_labels(image,box,padding=64,remove_colour=black)) if callable(getattr(ocr,'read_box_labels',None)) else None
        detections,local_field_review=review_owned_achromatic_fields(detections,rgb,reader,
            recognize=getattr(ocr,'recognize_symbol_views',None),
            **(pin_name_review or {}))
        warnings.append(dict(type='achromatic_ic_local_field_audit',**local_field_review))
    switch_model_words=(config.get('ocr',{}) or {}).get('switch_model_words',False)
    require(type(switch_model_words) is bool,'Switch model words require boolean opt-in')
    if switch_model_words:
        from .switch_model_words import recover_switch_model_words
        detections,switch_model_review=recover_switch_model_words(
            detections,texts,rgb,getattr(ocr,'recognize_symbol_views',None))
        warnings.append(dict(type='switch_model_word_audit',detail=switch_model_review))

    image_first_caps=((config.get('detector',{}) or {}).get('settings',{}) or {}).get('image_first_capacitors',False)
    require(isinstance(image_first_caps,bool),'Image-first capacitors require boolean opt-in')
    image_first_cap_review=None
    if image_first_caps:
        from .image_first_capacitors import recover_image_first_capacitors
        detections,image_first_cap_review=recover_image_first_capacitors(detections,texts,rgb)
        warnings.append(dict(type='image_first_capacitor_audit',
            primitives=image_first_cap_review['primitive_count'],
            replaced=image_first_cap_review['merge']['replaced'],
            added=image_first_cap_review['merge']['added'],
            unresolved_legacy=[d['reference'] for d in image_first_cap_review['merge']['unresolved_legacy']],
            unresolved_parameters=image_first_cap_review['parameters']['unresolved']))

    if connector_anchors:
        from .rectangular_connector_anchors import recover_connectors
        detections, connector_anchor_review = recover_connectors(detections, rgb,
            (lambda jobs: [ocr._read(job) for job in jobs]) if ocr is not None else None,
            include_slender=slender_connectors,
            read_numbers=getattr(ocr,'recognize_symbol_views',None) if slender_connectors else None,
            descriptive_models=descriptive_connectors,measured_captions=measured_connector_captions)
        warnings.append(dict(type='rectangular_connector_anchor_audit',detail=connector_anchor_review))

    if local_box_references:
        try:
            from .box_reference_review import recover_references
            detections, reference_report = recover_references(
                detections, rgb, lambda jobs: [ocr._read(job) for job in jobs], ocr.recognize_symbol_views,
                min_side=getattr(detector, 'rect_min_side', 40),
                max_wire_thickness=getattr(detector, 'max_wire_thickness', 8),
                include_triangles=local_triangle_references,
                reconcile_ownership=body_reference_ownership, context_texts=texts,
                known_models=getattr(detector, 'part_number_lookup', ()) if body_reference_ownership else ())
            if body_reference_ownership:
                warnings.append(dict(type='body_reference_ownership_audit',
                    context_reviews=reference_report.get('context_reference_reviews', []),
                    **reference_report['body_ownership']))
            warnings.append(dict(type='local_box_reference_audit', changes=reference_report['changes'],
                rejected=reference_report['rejected'], conflicts=reference_report['conflicting_references'],
                models=reference_report['models_changed'],
                recognition_views=reference_report['recognition_views']))
        except Exception as exc:
            warnings.append(dict(type='local_box_reference_failed', error_type=type(exc).__name__))

    lateral_body_ownership=((config.get('detector',{}) or {}).get('settings',{}) or {}).get('lateral_model_body_ownership',False)
    if not isinstance(lateral_body_ownership,bool):
        raise ValueError('Lateral model body ownership mode must be boolean')
    require(not lateral_body_ownership or body_reference_ownership and lateral_ic_references,
            'Lateral model body ownership requires body ownership and lateral pin references')
    if lateral_body_ownership:
        from .lateral_body_ownership import recover_lateral_bodies
        detections,lateral_body_report=recover_lateral_bodies(
            detections,rgb,texts,lambda jobs:[ocr._read(job) for job in jobs])
        warnings.append(dict(type='lateral_model_body_ownership_audit',detail=lateral_body_report))

    if detector is not None and not detections:
        warnings.append({"type": "no_symbol_detected",
                         "note": "器件库未匹配到任何符号；阈值或库版面可能不合适"})

    geometry_model_review = None
    if geometry_models and callable(getattr(ocr, 'read_box_labels', None)):
        from .unanchored_boxes import recover_modelled_boxes
        detections, geometry_model_review = recover_modelled_boxes(detections, rgb, ocr.read_box_labels)
        warnings.extend(geometry_model_review['warnings'])
        if geometry_diagnostics:
            warnings.append(dict(type='geometry_model_stage_audit', detail=geometry_model_review))
    triangle_body_rescan = None
    if triangle_rescan_enabled:
        reader = getattr(ocr, "recognize_symbol_views", None)
        if callable(reader):
            from .triangle_body_rescan import rescan_triangle_bodies
            detections, triangle_body_rescan = rescan_triangle_bodies(detections, texts, rgb, reader)
            warnings.extend(triangle_body_rescan["warnings"])
        else:
            warnings.append({"type": "triangle_body_rescan_reader_unavailable"})

    ic_model_review = None
    model_word_review = None
    if owned_model_words:
        from .owned_model_words import recover_model_words
        detections, model_word_review = recover_model_words(detections, rgb, texts,
            getattr(ocr, 'recognize_symbol_views', None), known=getattr(detector, 'part_number_lookup', ()),
            **({'opposite_faces':True} if opposite_model_faces else {}),
            **({'confirm_existing':True} if red_vendor_review else {}))
        warnings.extend(model_word_review['warnings'])
        warnings.append(dict(type='owned_model_word_audit', **model_word_review))
    if (config.get("model_recovery", {}) or {}).get("header_consensus", False):
        from .ic_model_review import recover_ic_models
        ic_model_review = recover_ic_models(
            detections, rgb, texts, ocr, known=getattr(detector, "part_number_lookup", ()))
        warnings.extend(ic_model_review["warnings"])

    passive_value_review = None
    if small_reference_mode:
        from .capacitor_parameter_binding import (bind_confirmed_capacitor_parameters,
                                                 withdraw_invalid_capacitor_parameters)
        capacitance_codes=(config.get('detector',{}).get('settings',{}) or {}).get('numeric_passive_values',False)
        detections,withdrawn_parameters=withdraw_invalid_capacitor_parameters(detections,allow_code=capacitance_codes)
        warnings.append(dict(type='untyped_capacitor_parameter_audit',**withdrawn_parameters))
        detections,confirmed_parameter_review=bind_confirmed_capacitor_parameters(detections,texts)
        warnings.append(dict(type='confirmed_capacitor_parameter_audit',**confirmed_parameter_review))
    if (config.get("detector", {}).get("settings", {}) or {}).get("recover_capacitor_geometry", False):
        from .passive_values import recover_capacitor_values
        passive_value_review = recover_capacitor_values(
            detections, rgb, ocr,
            allow_code=(config.get("detector", {}).get("settings", {}) or {}).get("numeric_passive_values", False))
        warnings.extend(passive_value_review["warnings"])

    owned_capacitor_review = None
    owned_capacitors_enabled = (config.get("detector", {}).get("settings", {}) or {}).get("owned_plate_capacitors", False)
    require(isinstance(owned_capacitors_enabled, bool), "Owned plate capacitor setting must be boolean")
    if owned_capacitors_enabled:
        from .owned_capacitor_recovery import recover_owned_capacitors
        detections, owned_capacitor_review = recover_owned_capacitors(detections, texts, rgb, ocr)
        warnings.extend(owned_capacitor_review["warnings"])

    oriented_resistor_review = None
    detector_settings = config.get("detector", {}).get("settings", {}) or {}
    if detector_settings.get("oriented_resistor_values", False):
        require(detector_settings.get("typed_resistor_values", False),
                "Oriented resistor values require typed resistor text roles")
        from .oriented_resistor_values import recover_values
        oriented_resistor_review = recover_values(detections, rgb, texts,
            getattr(ocr, "recognize_symbol_views", None))
        warnings.extend(oriented_resistor_review["warnings"])

    small_resistor_value_review = None
    if detector_settings.get("small_owned_resistors", False):
        from .same_side_resistor_values import recover_values, withdraw_incomplete
        small_resistor_value_review = recover_values(
            detections, rgb, getattr(ocr, "recognize_symbol_views", None))
        small_resistor_value_review["withdrawn_incomplete"] = withdraw_incomplete(detections)
        warnings.extend(small_resistor_value_review["warnings"])

    if contextual_zero_ohm:
        from .contextual_zero_ohm import recover_contextual_zero_ohm
        zero_ohm_review=recover_contextual_zero_ohm(detections,rgb,texts,
            getattr(ocr,'recognize_symbol_views',None),
            **({'measured_body_ownership':True} if zero_ohm_measured_body else {}))
        warnings.append(dict(type='contextual_zero_ohm_audit',detail=zero_ohm_review))

    pin_recovery = {"boxes_examined": 0, "pins_added": 0, "warnings": []}
    read_labels = getattr(ocr, "read_box_labels", None)
    if crop_boundary_guard and callable(read_labels):
        from .ocr_viewports import with_viewports
        ocr.read_box_labels = with_viewports(read_labels)
        read_labels = ocr.read_box_labels
    if getattr(detector, "ic_pins", False) and callable(read_labels):
        from .visible_ic_pins import recover_visible_ic_pins
        review_labels = None
        if (config.get("pin_recovery", {}) or {}).get("consensus", False):
            review_labels = getattr(ocr, "read_box_label_views", None)
        review_candidate_labels = None
        if review_library_candidates:
            from .ic_ocr_review import gray_reviews
            review_candidate_labels = lambda image, texts: gray_reviews(ocr, image, texts, remove_colour=False)
        pin_recovery = recover_visible_ic_pins(detections, rgb, read_labels,
            review_labels=review_labels, allow_lateral_references=lateral_ic_references,
            review_numbers=getattr(ocr, 'recognize_symbol_views', None) if isolated_pin_numbers else None,
            recover_isolated_numbers=isolated_pin_recovery, allow_geometry_models=geometry_models,
            measured_name_insets=measured_insets, measured_pin_crop=measured_pin_crop,
            review_expanded_labels=getattr(ocr, 'read_box_gray_label_views', None)
                if measured_pin_crop else None,
            read_owned_words=getattr(ocr, 'recognize_symbol_views', None) if lead_owned_words else None,
            context_number_review=context_number_review, identity_consensus=identity_consensus,
            repeated_name_bands=repeated_name_bands, review_library_candidates=review_library_candidates,
            review_candidate_labels=review_candidate_labels, crop_boundary_guard=crop_boundary_guard,
            complete_box_inventory=complete_box_inventory, inventory_limit=inventory_limit,
            **({'measured_word_rows':True} if measured_word_rows else {}))
        warnings.extend(pin_recovery["warnings"])
        if complete_box_inventory:
            warnings.append(dict(type='ic_pin_work_inventory', detail=pin_recovery['work_inventory']))
        if lead_owned_words:
            warnings.append(dict(type='lead_owned_word_stage_audit',
                                 detail=pin_recovery.get('lead_owned_words', [])))

    if red_vendor_review:
        from .vendor_pin_conflicts import review_red_word_conflicts
        review_options=pin_name_review or {}
        detections,red_name_review=review_red_word_conflicts(detections,rgb,
            pin_recovery.get('lead_owned_words',[]),
            (model_word_review or {}).get('confirmed_models',[]),
            review_options.get('vendor_tables',()),review_options.get('adjudicate'))
        pin_recovery['pins_added']+=len(red_name_review['added'])
        warnings.append(dict(type='red_vendor_name_review',detail=red_name_review))

    if single_terminal_frames:
        from .single_terminal_frames import recover_single_terminal_components
        detections,single_terminal_review=recover_single_terminal_components(
            detections,rgb,texts,getattr(ocr,'recognize_symbol_views',None))
        warnings.append(dict(type='single_terminal_frame_audit',**single_terminal_review))

    if (config.get("pin_recovery", {}) or {}).get("oriented_empty_boxes", False):
        from .oriented_pin_review import recover_oriented_pins
        oriented = recover_oriented_pins(detections, rgb, texts, ocr)
        pin_recovery["oriented_review"] = oriented
        warnings.extend(oriented["warnings"])

    closed_connector_review=None
    if closed_connectors:
        from .closed_connector_recovery import recover_closed_connectors
        detections,closed_connector_review=recover_closed_connectors(detections,rgb,ocr,dualrow_library)

    plain_connector_review = None
    if plain_connectors:
        from .plain_dualrow_evidence import recover_plain_dualrow_connectors
        detections,plain_connector_review=recover_plain_dualrow_connectors(detections,rgb,ocr,plain_library)

    interior_connector_review = None
    observed_conductor_mask, owned_conductor_review = None, None
    if interior_connectors:
        if owned_conductor_mode:
            from .owned_conductor_ink import recover_with_owned_conductor_ink
            options = config.get('wires',{}) or {}
            detections,interior_connector_review,observed_conductor_mask,owned_conductor_review = (
                recover_with_owned_conductor_ink(detections,rgb,ocr,
                    min_length=options.get('min_wire_length',45),
                    max_thickness=options.get('max_wire_thickness',5),
                    ink_threshold=options.get('ink_threshold',60.0)))
        else:
            from .interior_dualrow_recovery import recover_interior_dualrow_connectors
            detections,interior_connector_review=recover_interior_dualrow_connectors(detections,rgb,ocr)

    marked_cap_review = None
    if marked_caps:
        from .marked_neutral_capacitor import relocate_marked_capacitors
        detections,marked_cap_review=relocate_marked_capacitors(detections,texts,rgb,ocr)

    triangle_ic_review = None
    if triangle_ics:
        from .triangle_ic_recovery import recover_triangle_ics
        detections,triangle_ic_review=recover_triangle_ics(detections,rgb,ocr,triangle_library)

    split_diode_review = None
    if split_diodes:
        from .split_diode_recovery import recover_split_hollow_diodes, load_named_diode_models
        named_models=load_named_diode_models(named_diode_library) if named_diode_library else None
        detections,split_diode_review=recover_split_hollow_diodes(detections,texts,rgb,ocr,
            allow_terminal_hooks=split_hooks,named_models=named_models)

    named_socket_review = None
    if named_sockets:
        from .named_socket_recovery import recover_named_sockets
        detections,named_socket_review=recover_named_sockets(detections,rgb,ocr,socket_library)

    open_connector_review = None
    if (config.get("pin_recovery", {}) or {}).get("open_pin_banks", False):
        from .open_connector_recovery import recover_open_connectors
        detections, open_connector_review = recover_open_connectors(
            detections, rgb, texts, getattr(ocr, "recognize_symbol_views", None),
            pin_name_policy=config["pin_recovery"].get("open_bank_pin_name_policy"))
        warnings.extend(open_connector_review["warnings"])

    literal_ground_review=None
    if literal_grounds:
        from .literal_triangle_grounds import recover_literal_grounds
        detections,literal_ground_review=recover_literal_grounds(detections,rgb,ocr)

    triangle_ground_review = None
    if (config.get("pin_recovery", {}) or {}).get("triangle_grounds", False):
        from .triangle_ground import refine_triangle_grounds
        detections, triangle_ground_review = refine_triangle_grounds(detections, rgb)

    prewire_arrow_review = None
    if prewire_arrow_pins:
        from .power_arrow_evidence import seed_arrow_power_contacts
        detections, prewire_arrow_review = seed_arrow_power_contacts(detections, rgb,
                                                                  lateral_labels=lateral_arrow_labels)
    duplicate_reference_review = None
    if verify_duplicate_references:
        from .duplicate_identity_review import review_references
        reader = (lambda jobs: [ocr._read(job) for job in jobs]) if callable(getattr(ocr, '_read', None)) else None
        detections, duplicate_reference_review = review_references(detections, rgb, reader)
        warnings.extend(duplicate_reference_review['warnings'])
        warnings.append(dict(type='duplicate_reference_audit',
            confirmed=duplicate_reference_review['confirmed'], unresolved=duplicate_reference_review['unresolved'],
            reviews=duplicate_reference_review['reviews'],
            views=duplicate_reference_review['views']))
    missing_cap_columns=(config.get('pin_recovery',{}) or {}).get('missing_capacitor_columns',False)
    require(type(missing_cap_columns) is bool,'Missing capacitor columns require boolean opt-in')
    if missing_cap_columns:
        from .capacitor_primitive_inventory import observe_capacitor_inventory
        from .capacitor_text_column import build_missing_column_capacitors
        inventory=observe_capacitor_inventory(rgb,complete_plate_gap_bounds=True)
        detections,column_review=build_missing_column_capacitors(detections,texts,inventory,rgb)
        warnings.append(dict(type='missing_capacitor_column_audit',**column_review))
    geometry_first_frames=(config.get('pin_recovery',{}) or {}).get('geometry_first_frames',False)
    require(type(geometry_first_frames) is bool and (not geometry_first_frames or
        (config.get('pin_recovery',{}) or {}).get('measured_terminal_banks') is True),
        'Geometry-first frames require boolean opt-in and measured terminal banks')
    if geometry_first_frames:
        from .frame_body_inventory import observe_frame_bodies
        from .frame_text_ownership import (terminal_inventory_from_frames,classify_owned_frames,
                                          merge_frame_observations,seed_unresolved_frame_pins)
        from .frame_caption_detection import detect_caption_observations
        frame_inventory=terminal_inventory_from_frames(observe_frame_bodies(rgb))
        frame_reader=(lambda jobs:[ocr._read(job) for job in jobs]) if callable(getattr(ocr,'_read',None)) else None
        frame_words=detect_caption_observations(rgb,frame_inventory,frame_reader)
        frame_classification=classify_owned_frames(frame_inventory,frame_words,texts)
        detections,frame_merge=merge_frame_observations(detections,frame_classification)
        detections,frame_pin_review=seed_unresolved_frame_pins(detections,frame_classification,frame_merge,frame_words,rgb)
        warnings.append(dict(type='geometry_first_frame_audit',classified=len(frame_classification['bodies']),
            pairs=sum(len(b['observed_pairs']) for b in frame_classification['bodies']),
            views=frame_words['views'],classification_rejected=frame_classification['rejected'],
            pin_review=frame_pin_review,**frame_merge))
    if circular_devices:
        from .source_circular_devices import recover_source_circular_devices
        detections,circular_review=recover_source_circular_devices(detections,rgb,texts,
            getattr(ocr,'recognize_symbol_views',None),circular_category_facts,circular_terminal_facts)
        warnings.append(dict(type='source_circular_device_audit',detail=circular_review))
    raw_detection_count = len(detections)
    detections, geometry_only, identity_warnings = _select_component_detections(detections)
    warnings.extend(identity_warnings)
    identity_selection = dict(input_count=raw_detection_count, selected_count=len(detections),
                              geometry_only_count=len(geometry_only), policy='keep_first')
    wire_cut_points = [tuple(pin["point"]) for item in detections
                       for pin in item.get("pins", [])]
    wire_pin_sources = None
    if (config.get("wires", {}) or {}).get("record_connector_provenance", False):
        wire_pin_sources = [{"component": item["designator"], "pin": str(pin["number"]),
                             "point": list(pin["point"])}
                            for item in detections for pin in item.get("pins", [])]
    from .capacitor_geometry import correct_polar_capacitor_geometry
    correct_polar_capacitor_geometry(detections, rgb)
    _calibrate_capacitor_pins(detections, rgb)
    _rescale_passive_pins(detections)
    if (config.get('pin_recovery',{}) or {}).get('observed_capacitor_axis_recovery',False):
        from .passive_axis_recovery import recover_capacitor_axes, refresh_axis_cut_points
        detections,axis_review=recover_capacitor_axes(detections,rgb)
        wire_cut_points,wire_pin_sources=refresh_axis_cut_points(
            detections,axis_review,wire_cut_points,wire_pin_sources)
        warnings.append(dict(type='observed_capacitor_axis_audit',**axis_review))
    capacitor_rebinding=(config.get('pin_recovery',{}) or {}).get('rebind_disproven_capacitors',False)
    require(type(capacitor_rebinding) is bool,'Capacitor rebinding requires boolean opt-in')
    if capacitor_rebinding:
        from .capacitor_rebinding import rebind_disproven_capacitors
        from .passive_axis_recovery import refresh_axis_cut_points
        detections,rebind_review=rebind_disproven_capacitors(detections,texts,rgb)
        wire_cut_points,wire_pin_sources=refresh_axis_cut_points(
            detections,rebind_review,wire_cut_points,wire_pin_sources)
        warnings.append(dict(type='capacitor_rebinding_audit',**rebind_review))
    observed_passive_review = None
    observed_voltage_review = None
    filled_port_review = None
    if observed_passive_mode and (observed_conductor_mask is not None or independent_passives):
        from .observed_passive_contacts import refine_chromatic_passives,annotate_passive_contact_evidence
        annotate_only=passive_evidence_only and observed_conductor_mask is None
        observe=annotate_passive_contact_evidence if annotate_only else refine_chromatic_passives
        detections,observed_passive_review=observe(detections,rgb)
        if independent_passives:
            warnings.append(dict(type='independent_passive_observation_audit',
                conductor_mask_available=observed_conductor_mask is not None,
                updated=len(observed_passive_review.get('updated',[])),
                evidence_only=passive_evidence_only and observed_conductor_mask is None,
                annotated=len(observed_passive_review.get('annotated',[])),
                rejected=len(observed_passive_review.get('rejected',[])),
                budget_exceeded=observed_passive_review.get('budget_exceeded',False)))
        if observed_voltage_mode and observed_conductor_mask is not None:
            if all(d.get('interior_dualrow_image_evidence') is True or
                   d.get('observed_passive_contacts') is not None for d in detections):
                from .observed_voltage_contacts import recover_observed_voltages
                detections,observed_voltage_review=recover_observed_voltages(
                    detections,rgb,ocr,observed_conductor_mask)
            else:
                observed_voltage_review=dict(added=[],rejected=[dict(reason='unverified_existing_inventory')])
        if filled_ports_mode and observed_conductor_mask is not None and all(d.get('interior_dualrow_image_evidence') is True or
                                    d.get('observed_passive_contacts') is not None for d in detections):
            from .filled_port_recovery import recover_filled_ports
            detections,filled_port_review=recover_filled_ports(detections,rgb,ocr,observed_conductor_mask)
        if not annotate_only:
            wire_cut_points=[tuple(pin['point']) for item in detections for pin in item.get('pins',[])]
            if wire_pin_sources is not None:
                wire_pin_sources=[dict(component=item['designator'],pin=str(pin['number']),point=list(pin['point']))
                                  for item in detections for pin in item.get('pins',[])]
    if small_reference_mode:
        detections,withdrawn_parameters=withdraw_invalid_capacitor_parameters(detections,allow_code=capacitance_codes)
        warnings.append(dict(type='final_untyped_capacitor_parameter_audit',**withdrawn_parameters))
    measured_banks=(config.get('pin_recovery',{}) or {}).get('measured_terminal_banks',False)
    require(type(measured_banks) is bool,'Measured terminal banks require boolean opt-in')
    joint_bank_constraints=(config.get('pin_recovery',{}) or {}).get('joint_bank_constraints',False)
    require(type(joint_bank_constraints) is bool and (not joint_bank_constraints or measured_banks),
            'Joint bank constraints require measured terminal banks and boolean opt-in')
    weak_bank_conflicts=(config.get('pin_recovery',{}) or {}).get('ignore_weak_bank_number_conflicts',False)
    require(type(weak_bank_conflicts) is bool and (not weak_bank_conflicts or measured_banks),
            'Weak bank number conflicts require measured terminal banks and boolean opt-in')
    if measured_banks:
        from .terminal_bank_recovery import recover_terminal_banks,refresh_bank_cut_points
        before_banks=detections
        detections,bank_review=recover_terminal_banks(detections,rgb,ocr,getattr(detector,'pin_library',{}),
            joint_constraints=joint_bank_constraints,ignore_weak_number_conflicts=weak_bank_conflicts)
        wire_cut_points,wire_pin_sources=refresh_bank_cut_points(
            before_banks,detections,bank_review,wire_cut_points,wire_pin_sources)
        warnings.append(dict(type='measured_terminal_bank_audit',**bank_review))
    if aligned_connectors:
        from .aligned_terminal_banks import recover_aligned_numbered_connectors
        from .terminal_bank_recovery import refresh_bank_cut_points
        before_aligned=detections
        detections,aligned_review=recover_aligned_numbered_connectors(detections,rgb,
            getattr(ocr,'recognize_symbol_views',None),pin_name_policy=aligned_name_policy)
        wire_cut_points,wire_pin_sources=refresh_bank_cut_points(
            before_aligned,detections,aligned_review,wire_cut_points,wire_pin_sources)
        warnings.append(dict(type='aligned_numbered_connector_audit',detail=aligned_review))
    components, pins, component_warnings = _component_entries(detections)
    warnings.extend(component_warnings)

    wire_settings = config.get("wires", {}) or {}
    ground_anchor_review = None
    connector_provenance = None
    owned_led_review = None
    resistor_contact_review = None
    strategy = wire_settings.get("strategy", "legacy")
    owned_frame_barriers=wire_settings.get('owned_complete_frame_barriers',False)
    require(type(owned_frame_barriers) is bool and (not owned_frame_barriers or strategy=='strokes'),
            'Owned complete frame barriers require boolean opt-in and strokes extraction')
    owned_led_enabled = (config.get("pin_recovery", {}) or {}).get("owned_led_contacts", False)
    hollow_led_enabled = (config.get("pin_recovery", {}) or {}).get("hollow_led_contacts", False)
    measured_hollow_axis = (config.get("pin_recovery", {}) or {}).get("measured_hollow_led_axis", False)
    require(not measured_hollow_axis or hollow_led_enabled,
            "Measured hollow LED axis requires hollow LED contacts")
    require(not hollow_led_enabled or owned_led_enabled,
            "Hollow LED contacts require owned LED review")
    require(not owned_led_enabled or strategy == "strokes", "Owned LED geometry requires strokes extraction")
    resistor_contacts_enabled = (config.get("pin_recovery", {}) or {}).get("resistor_contacts", False)
    require(not resistor_contacts_enabled or strategy == "strokes",
            "Resistor contact geometry requires strokes extraction")
    coil_contacts_enabled = (config.get("pin_recovery", {}) or {}).get("owned_coil_contacts", False)
    require(not coil_contacts_enabled or strategy == "strokes", "Coil contacts require strokes extraction")
    coil_contact_fallback = (config.get("pin_recovery", {}) or {}).get("coil_nearest_contact_fallback", False)
    require(isinstance(coil_contact_fallback, bool), "Coil nearest contact fallback must be boolean")
    require(not coil_contact_fallback or coil_contacts_enabled, "Coil contact fallback requires owned coil contacts")
    coil_complete_profile=(config.get('pin_recovery',{}) or {}).get('coil_complete_arc_profile',False)
    if not isinstance(coil_complete_profile,bool):
        raise ValueError('Coil complete arc profile mode must be boolean')
    require(not coil_complete_profile or coil_contact_fallback,
            'Coil complete arc profile requires nearest contact fallback')
    coil_axial_contact=(config.get('pin_recovery',{}) or {}).get('coil_axial_terminal_contact',False)
    require(isinstance(coil_axial_contact,bool), 'Coil axial terminal contact must be boolean')
    require(not coil_axial_contact or coil_complete_profile,
            'Coil axial terminal contact requires complete arc profile')
    coil_junction_necks=(config.get('pin_recovery',{}) or {}).get('coil_junction_neck_contacts',False)
    require(type(coil_junction_necks) is bool and (not coil_junction_necks or coil_axial_contact),
            'Coil junction neck contacts require boolean opt-in and axial contact mode')
    coil_nominal_alternatives=(config.get('pin_recovery',{}) or {}).get('coil_nominal_shape_alternatives',False)
    require(type(coil_nominal_alternatives) is bool and (not coil_nominal_alternatives or coil_contacts_enabled),
            'Nominal coil shape alternatives require boolean opt-in and owned coil contacts')
    coil_contact_review = None
    diode_contacts_enabled = (config.get("pin_recovery", {}) or {}).get("owned_diode_contacts", False)
    require(not diode_contacts_enabled or strategy == "strokes", "Diode contacts require strokes extraction")
    diode_contact_review = None
    capacitor_geometry_enabled = (config.get("pin_recovery", {}) or {}).get("owned_capacitor_contacts", False)
    require(not capacitor_geometry_enabled or strategy == "strokes", "Capacitor contacts require strokes extraction")
    capacitor_geometry_review = None
    if strategy == "legacy":
        wires, junctions, mask, wire_report = extract_wires(
            rgb, wire_settings, [*detections, *geometry_only], texts)
        as_lists = [[[float(a[0]), float(a[1])], [float(b[0]), float(b[1])]]
                    for a, b in wires]
        connector_lists = []
    elif strategy == "strokes":
        # Measured: the legacy green/mono mask recovers 96.8% of the ground-truth
        # wire pixels but only 6.2% of the ground-truth *segments*, because it
        # returns maximal collinear runs and the ground truth splits at every
        # junction. See pcb_plan1/wire.py.
        from .wire import extract_segments
        # ``_component_entries`` already normalised pins to {"point": {"x", "y"}}.
        pin_points = wire_cut_points
        boxes = []
        for item in [*detections, *geometry_only]:
            box = item.get("wire_bbox", item["bbox"])
            if box is not None:
                boxes.append(box)
        from .ground_geometry import overlapping_ground_boxes
        boxes.extend(overlapping_ground_boxes([*detections, *geometry_only],
                                              wire_settings.get("min_wire_length", 60)))
        from .led_geometry import overlapping_led_boxes
        boxes.extend(overlapping_led_boxes([*detections, *geometry_only],
                                           wire_settings.get("min_wire_length", 60)))
        extraction_options = {}
        if single_terminal_frames:
            from .single_terminal_frames import (single_terminal_body_regions,
                                                 measured_multiterminal_body_regions,
                                                 measured_single_terminal_body_regions)
            multi_body_regions,multi_body_review=measured_multiterminal_body_regions(rgb)
            single_body_regions,single_body_review=measured_single_terminal_body_regions(rgb)
            extraction_options['owned_regions']=[*single_terminal_body_regions(detections),
                *single_body_regions,*multi_body_regions]
            warnings.append(dict(type='measured_multiterminal_body_barrier_audit',**multi_body_review))
            warnings.append(dict(type='unlabelled_single_terminal_body_barrier_audit',**single_body_review))
        if observed_conductor_mask is not None:
            extraction_options['observed_wire_mask'] = observed_conductor_mask
        if wire_settings.get("ground_tip_connectivity", False):
            from .symbol_ownership import ground_connectivity_anchors
            anchors, ground_anchor_review = ground_connectivity_anchors(rgb, detections)
            extraction_options["connectivity_anchors"] = anchors
        result = extract_segments(rgb, texts, boxes, pin_points, wire_settings, **extraction_options)
        if resistor_contacts_enabled:
            from .resistor_contact_geometry import rebuild_resistor_contacts
            rebuilt = rebuild_resistor_contacts(rgb, texts, detections, components, pins,
                pin_points, boxes, result, wire_settings, extraction_options,
                dict(config.get("topology", {}) or {}))
            detections, pins = rebuilt["detections"], rebuilt["pins"]
            result, pin_points = rebuilt["extraction"], rebuilt["pin_points"]
            resistor_contact_review = rebuilt["report"]
            boxes=rebuilt.get('boxes',boxes)
            extraction_options=rebuilt.get('extraction_options',extraction_options)
            if wire_pin_sources is not None:
                for i, (item, pin) in enumerate((d, p) for d in detections for p in d.get("pins", [])):
                    if item["designator"] in resistor_contact_review["committed"]:
                        wire_pin_sources[i]["point"] = list(pin["point"])
        if coil_contacts_enabled:
            from .coil_contact_geometry import rebuild_coil_contacts
            rebuilt = rebuild_coil_contacts(rgb, texts, detections, components, pins,
                pin_points, boxes, result, wire_settings, extraction_options,
                dict(config.get("topology", {}) or {}), nearest_contact_fallback=coil_contact_fallback,
                complete_arc_profile=coil_complete_profile, axial_terminal_contact=coil_axial_contact,
                junction_neck_contacts=coil_junction_necks,nominal_shape_alternatives=coil_nominal_alternatives)
            detections, pins = rebuilt["detections"], rebuilt["pins"]
            result, pin_points = rebuilt["extraction"], rebuilt["pin_points"]
            coil_contact_review = rebuilt["report"]
            boxes=rebuilt.get('boxes',boxes)
            if wire_pin_sources is not None:
                for i, (item, pin) in enumerate((d, p) for d in detections for p in d.get("pins", [])):
                    if item["designator"] in coil_contact_review["committed"]:
                        wire_pin_sources[i]["point"] = list(pin["point"])
        if diode_contacts_enabled:
            from .diode_contact_geometry import rebuild_diode_contacts
            rebuilt = rebuild_diode_contacts(rgb, texts, detections, components, pins,
                pin_points, boxes, result, wire_settings, extraction_options,
                dict(config.get("topology", {}) or {}))
            detections, pins = rebuilt["detections"], rebuilt["pins"]
            result, pin_points = rebuilt["extraction"], rebuilt["pin_points"]
            diode_contact_review = rebuilt["report"]
            extraction_options = rebuilt.get("extraction_options", extraction_options)
            if wire_pin_sources is not None:
                for i, (item, pin) in enumerate((d, p) for d in detections for p in d.get("pins", [])):
                    if item["designator"] in diode_contact_review["committed"]:
                        wire_pin_sources[i]["point"] = list(pin["point"])
        if capacitor_geometry_enabled:
            from .capacitor_contact_geometry import rebuild_capacitor_contacts
            rebuilt = rebuild_capacitor_contacts(rgb, texts, detections, components, pins,
                pin_points, boxes, result, wire_settings, extraction_options,
                dict(config.get("topology", {}) or {}))
            detections, pins = rebuilt["detections"], rebuilt["pins"]
            result, pin_points = rebuilt["extraction"], rebuilt["pin_points"]
            capacitor_geometry_review = rebuilt["report"]
            extraction_options = rebuilt.get("extraction_options", extraction_options)
            if wire_pin_sources is not None:
                for i, (item, pin) in enumerate((d, p) for d in detections for p in d.get("pins", [])):
                    if item["designator"] in capacitor_geometry_review["committed"]:
                        wire_pin_sources[i]["point"] = list(pin["point"])
        if owned_led_enabled:
            from .led_geometry import plan_owned_led_contacts
            from .topology import project
            owned_led_review = plan_owned_led_contacts(rgb, detections, result["junctions"],
                                                       allow_hollow=hollow_led_enabled,
                                                       measured_hollow_axis=measured_hollow_axis)
            owned_led_review["committed"] = []
            plans = {u["component"]: u for u in owned_led_review["updates"]}
            if plans:
                flat = [(item, pin) for item in detections for pin in item.get("pins", [])]
                require(len(flat) == len(pin_points), "Owned LED source pin count changed")
                trial_points = [tuple(plans[item["designator"]]["evidence"]["pins"]["pin_" + str(pin["number"])]["point"])
                                if item["designator"] in plans else pin_points[i]
                                for i, (item, pin) in enumerate(flat)]
                regions = [box for u in plans.values() for box in u["regions"]]
                trial = extract_segments(rgb, texts, boxes, trial_points, wire_settings,
                    owned_regions=[*extraction_options.get("owned_regions", []), *regions],
                    **{k: v for k, v in extraction_options.items() if k != "owned_regions"})
                barriers = [j["point"] for j in trial["junctions"] if j.get("connected") is False]
                conflicts = any(math.dist(q, p["point"]) <= 2
                                for q in barriers for u in plans.values() for p in u["evidence"]["pins"].values())
                conflicts = conflicts or any(project(q, s)[0] <= 2
                                             for q in barriers for u in plans.values() for s in u["connectors"])
                if conflicts:
                    owned_led_review["rejected"].append({"reason": "post_extraction_disconnection"})
                else:
                    result, pin_points = trial, trial_points
                    for i, (item, _) in enumerate(flat):
                        if wire_pin_sources is not None and item["designator"] in plans:
                            wire_pin_sources[i]["point"] = list(trial_points[i])
                    for item in detections:
                        cid = item["designator"]
                        if cid not in plans:
                            continue
                        u = plans[cid]
                        model = u["evidence"]
                        item["bbox"] = list(model["body_bbox"])
                        a, b, c, d = model["body_bbox"]
                        item["centre"] = [(a + c) / 2, (b + d) / 2]
                        item["orientation"] = "v" if model["rotation"] % 2 == 0 else "h"
                        item["output_bbox"] = list(u["output_bbox"])
                        item['image_cluster']=dict(u.get('image_cluster',item['image_cluster']))
                        item["visible_passive_pins"] = True
                        item["pins"] = [{"number": k.removeprefix("pin_"), "name": p["pinname"],
                                         "point": list(p["point"])} for k, p in model["pins"].items()]
                        contact_kinds={p['pin']:p['kind'] for p in u['contacts']}
                        item['measured_terminal_routes']={
                            'kind':'committed_owned_contacts','reference':cid,
                            'bbox':list(model['body_bbox']),
                            'pins':{k.removeprefix('pin_'):dict(point=list(p['point']),
                                    body_point=list(p['body_point']),contact_kind=contact_kinds[k])
                                    for k,p in model['pins'].items()}}
                        pins[cid] = {k: {"pinname": p["pinname"],
                                         "point": {"x": p["point"][0], "y": p["point"][1]}}
                                     for k, p in model["pins"].items()}
                        components[cid]["bbox"] = list(u["output_bbox"])
                    owned_led_review["committed"] = list(plans)
        if owned_frame_barriers:
            from .measured_frame_barriers import rebuild_owned_frame_barriers
            rebuilt=rebuild_owned_frame_barriers(rgb,texts,components,pins,pin_points,boxes,result,
                wire_settings,extraction_options,dict(config.get('topology',{}) or {}))
            result=rebuilt['extraction'];extraction_options=rebuilt['extraction_options']
            warnings.append(dict(type='owned_complete_frame_barrier_audit',detail=rebuilt['report']))
        as_lists = [[[float(a[0]), float(a[1])], [float(b[0]), float(b[1])]]
                    for a, b in result["segments"]]
        # Short pieces dropped by ``min_segment_length``: real ink, but not a
        # drawn edge. Topology uses them to join a pin to its rail; they are
        # never emitted as net edges. See ``wire.extract_segments``.
        connector_lists = [[[float(a[0]), float(a[1])], [float(b[0]), float(b[1])]]
                           for a, b in result["connectors"]]
        if wire_settings.get("record_connector_provenance", False):
            require(len(wire_pin_sources) == len(pin_points), "Connector source pin count changed")
            require(len(result["connector_provenance"]) == len(connector_lists),
                    "Connector provenance count mismatch")
            connector_provenance = {
                "stage": "wire_extraction", "coordinate_system": "image_top_left",
                "connectors": result["connector_provenance"],
                "pin_sources": wire_pin_sources,
                "anchor_sources": [{"component": row["component"], "point": list(row["point"])}
                                   for row in (ground_anchor_review or {}).get(
                                       "eligible_for_existing_contact_checks", [])]}
        mask = result["mask"]
        # Dot/no-dot at interior X crossings. ``cut_runs`` turns a crossing into a
        # shared endpoint, so without this the kernel can no longer tell a join
        # from a cross and merges every one of them. See ``wire.junction_dots``.
        junctions = result["junctions"]
        if result.get('measured_junction_review') is not None:
            warnings.append(dict(type='measured_stroke_junction_audit',detail=result['measured_junction_review']))
        wire_report = {"mask_mode": "strokes", "segments": len(as_lists),
                       "connectors": len(connector_lists),
                       "counts": result["counts"], "cut_sources": result["cut_sources"],
                       "foreground_pixels": int(mask.sum()),
                       "limitations": result["notes"]}
    else:
        raise ValueError(f"不支持的 wires.strategy: {strategy}")

    if owned_led_review and owned_led_review["committed"]:
        for update in owned_led_review["updates"]:
            for segment in update["connectors"]:
                if connector_provenance is not None:
                    connector_provenance["connectors"].append({"index": len(connector_lists),
                        "kind": "owned_led_contact", "component": update["component"],
                        "segment": [list(p) for p in segment], "stage": "owned_symbol_review"})
                connector_lists.append([list(p) for p in segment])
        wire_report["connectors"] = len(connector_lists)
        wire_report["counts"]["owned_led_contacts"] = sum(len(u["connectors"]) for u in owned_led_review["updates"])

    from .power import attach_power_pins
    power_options = {}
    if (config.get("output_refinement", {}) or {}).get("voltage_body_boxes", False):
        power_options = {"rgb": rgb, "fit_voltage_bodies": True}
    if (config.get("pin_refinement", {}) or {}).get("voltage_body_contacts", False):
        require(bool(power_options), "Voltage contacts require voltage_body_boxes")
        power_options["refine_voltage_contacts"] = True
        power_options["emitted_segments"] = as_lists
    attach_power_pins(detections, pins, as_lists + connector_lists,
                      components=components, **power_options)
    missing_arrow_review = None
    if missing_arrow_pins:
        from .power_arrow_evidence import recover_missing_arrow_pins
        # Mutate emitted wires only; topology-only connectors remain separate.
        missing_arrow_review = recover_missing_arrow_pins(
            detections, pins, as_lists, rgb, components=components, junctions=junctions,
            support_segments=as_lists+connector_lists)
        if arrow_diagnostics:
            warnings.append(dict(type='arrow_power_stage_audit', detail=missing_arrow_review))
    if resistor_numeric_literals:
        from .owned_resistor_literals import bind_owned_resistor_literals
        literal_review=bind_owned_resistor_literals(detections,small_word_review['numeric_literals'],(width,height))
        for row in literal_review['updates']:
            components[row['component']]['value']=row['value']
        warnings.append(dict(type='owned_resistor_literal_audit',detail=literal_review))
    for item in detections:
        output_bbox = item.get("output_bbox")
        if output_bbox is not None and item["designator"] in components:
            components[item["designator"]]["bbox"] = output_bbox

    perception = {
        "coordinate_system": "image_top_left",
        "image_size": [int(width), int(height)],
        "components": components,
        "pins": pins,
        "wires": as_lists,
        "connectors": connector_lists,
        # extract_wires yields junction dicts: {"point": [x, y], "connected": bool|None}
        "junctions": [{"point": [float(entry["point"][0]), float(entry["point"][1])],
                       "connected": bool(entry["connected"])}
                      for entry in junctions if entry.get("connected") is not None],
        # Label scope must be resolved by a dedicated module; never merged by string here.
        "logical_groups": [],
    }

    from .pin_refinement import refine_box_pin_tips, refine_output_pin_tips
    if connector_provenance is not None:
        perception["connector_provenance"] = connector_provenance
    refine_box_pin_tips(perception, rgb, topology_safe=True)
    if traced_labels:
        from .traced_wire_labels import review_traced_wire_labels
        traced_label_review=review_traced_wire_labels(
            rgb,detections,texts,getattr(ocr,'recognize_symbol_views',None))
        perception['logical_groups'].extend(
            [[member.rsplit('.',1)[0],member.rsplit('.',1)[1]] for member in group]
            for group in traced_label_review['groups'].values())
        warnings.append(dict(type='traced_wire_label_audit',
            logical_groups_added=len(traced_label_review['groups']),logical_merge_authorized=True,
            **traced_label_review))
    gray_port_observation=None
    gray_port_rows=[]
    if gray_label_links or bare_label_links:
        try:
            from .gray_net_labels import read_labels as read_gray_labels
            from .gray_label_attachments import attach as attach_gray_labels
            label_rows = read_gray_labels(rgb, texts, ocr.recognize_symbol_views,
                **({'measured_contacts':True,'semantic_identifiers':port_identifier_semantics}
                   if measured_gray_ports else {})) if gray_label_links else []
            if measured_gray_ports:
                from .gray_net_labels import observed_port_proposals
                gray_port_observation=observed_port_proposals(label_rows)
                gray_port_rows=label_rows
                label_rows=[]
            flat_pins = [dict(member=cid+'.'+key.removeprefix('pin_'),
                point=[pin['point']['x'], pin['point']['y']])
                for cid, group in perception['pins'].items() for key, pin in group.items()]
            if bare_label_links:
                try:
                    from .bare_net_labels import propose as propose_bare_labels, review as review_bare_labels
                    box_ids = {cid for cid, component in components.items() if component['type'] == 'box'}
                    box_pins = [pin for pin in flat_pins if pin['member'].rsplit('.', 1)[0] in box_ids]
                    boxes = [components[cid]['bbox'] for cid in box_ids]
                    proposal = propose_bare_labels(rgb, texts, box_pins, boxes)
                    bare = review_bare_labels(rgb, proposal, box_pins, ocr.recognize_symbol_views)
                    label_rows.extend(bare['candidates'])
                    warnings.append(dict(type='bare_label_stage_audit', candidates=len(bare['candidates']),
                        eligible=sum(row['eligible_label'] is not None for row in bare['candidates'])))
                except Exception as exc:
                    warnings.append(dict(type='bare_label_review_failed', error_type=type(exc).__name__))
            label_report = attach_gray_labels(rgb, label_rows, flat_pins,
                **({'power_local':True} if measured_gray_ports else {}))
            perception['logical_groups'].extend(
                [[member.rsplit('.', 1)[0], member.rsplit('.', 1)[1]] for member in group]
                for group in label_report['groups'].values())
            warnings.append(dict(type='gray_label_stage_audit', groups=label_report['groups'],
                rejected=len(label_report['rejected']), conflicts=label_report['conflicted_members']))
        except Exception as exc:
            warnings.append(dict(type='gray_label_review_failed', error_type=type(exc).__name__))

    topo_settings = dict(config.get("topology", {}) or {})
    measured_cap_ground=(config.get('topology_refinement',{}) or {}).get('measured_capacitor_ground_contacts',False)
    require(isinstance(measured_cap_ground,bool),'Measured capacitor ground contacts must be boolean')
    require(not measured_cap_ground or observed_passive_mode and
            (config.get('topology_refinement',{}) or {}).get('triangle_ground_contacts',False),
            'Measured capacitor grounds require measured passive and current triangle contact stages')
    triangle_contact_review = None
    if (config.get("topology_refinement", {}) or {}).get("triangle_ground_contacts", False):
        require(triangle_ground_review is not None, "Triangle contacts require current triangle geometry")
        from .triangle_contacts import add_triangle_contacts
        perception, triangle_contact_review = add_triangle_contacts(
            perception, rgb, detections, triangle_ground_review, topo_settings,
            **({'measured_capacitor_sources':True} if measured_cap_ground else {}))
        warnings.extend(triangle_contact_review["warnings"])
        if measured_cap_ground:
            warnings.append(dict(type='measured_capacitor_ground_audit',detail=dict(
                targets=triangle_contact_review.get('verified_ground_targets',0),
                sources=triangle_contact_review.get('measured_capacitor_source_count',0),
                accepted=[r['pin'] for r in triangle_contact_review['accepted']],
                rejected=triangle_contact_review['rejected'])))
        wire_report["connectors"] = len(perception["connectors"])
    diode_body_review = None
    diode_body_enabled = (config.get("topology_refinement", {}) or {}).get("owned_diode_body_barriers", False)
    require(isinstance(diode_body_enabled, bool), "Diode body barriers setting must be boolean")
    if diode_body_enabled:
        from .diode_body_barrier import remove_owned_diode_body_strokes
        perception, diode_body_review = remove_owned_diode_body_strokes(perception, rgb, topo_settings)
        wire_report["connectors"] = len(perception["connectors"])
    axial_body_review = None
    if axial_barrier_enabled:
        from .axial_body_barrier import isolate_axial_bodies
        transition_components = ((split_diode_review['added']+split_diode_review['updated'])
                                 if split_diode_review is not None else ())
        perception, axial_body_review = isolate_axial_bodies(perception, rgb, topo_settings,
                                                           transition_components=transition_components)
        wire_report["segments"] = len(perception["wires"])
        wire_report["connectors"] = len(perception["connectors"])
    unowned_body_review = None
    if unowned_barrier_enabled:
        from .unowned_body_barrier import isolate_unowned_bodies
        perception, unowned_body_review = isolate_unowned_bodies(perception, rgb, topo_settings)
        warnings.append(dict(type='unowned_axial_body_audit',
            committed=unowned_body_review['committed'], rejected=unowned_body_review['rejected'],
            changes=len(unowned_body_review['changes']),
            budget_exceeded=unowned_body_review['inventory']['budget_exceeded']))
        wire_report['segments'] = len(perception['wires'])
        wire_report['connectors'] = len(perception['connectors'])
    if short_green_leads:
        from .owned_short_green_leads import recover_short_green_leads
        perception, short_green_review = recover_short_green_leads(perception, rgb)
        warnings.append(dict(type='owned_short_green_lead_audit', detail=short_green_review))
        wire_report['segments'] = len(perception['wires'])
    connector_frame_barrier = (config.get("pin_recovery") or {}).get("connector_frame_barrier", False)
    require(type(connector_frame_barrier) is bool, "Connector frame barrier requires boolean opt-in")
    if connector_frame_barrier:
        from .connector_frame_barrier import exclude_connector_frame_walls

        perception, removed = exclude_connector_frame_walls(perception, rgb)
        if removed:
            warnings.append(dict(type="connector_frame_wall_removal", segments=removed))
            wire_report["segments"] = len(perception["wires"])
            wire_report["connectors"] = len(perception["connectors"])
    official, topo_report = build_graph(perception, **topo_settings)

    from .passive_recovery import refine_floating_inductor_contacts
    if refine_floating_inductor_contacts(perception, official, rgb,
                                         wire_settings.get("ink_threshold", 60.0)):
        official, topo_report = build_graph(perception, **topo_settings)

    from .wire_refinement import refine_wire_endpoints, split_visible_symbol_branches
    y_origin = height if topo_settings.get("y_mode") == "continuous" else height - 1
    split_visible_symbol_branches(official, rgb, y_origin,
                                  wire_settings.get("ink_threshold", 60.0))
    refine_output_pin_tips(official, rgb, y_origin)
    refine_wire_endpoints(official, rgb, y_origin,
                          wire_settings.get("ink_threshold", 60.0))
    if (config.get("wire_refinement", {}) or {}).get("capacitor_contacts", False):
        refine_wire_endpoints(official, rgb, y_origin,
                              wire_settings.get("ink_threshold", 60.0), component_types={"c"},
                              require_contact_colour=True)

    isolated_review = None
    read_black_views = getattr(ocr, "read_box_black_label_views", None)
    if (config.get("pin_recovery", {}) or {}).get("review_isolated_numbers", False) and callable(read_black_views):
        from .isolated_pin_review import review_isolated_output_pins
        isolated_review = review_isolated_output_pins(
            official, rgb, y_origin, read_black_views, getattr(detector, "pin_library", {}))
        warnings.extend(isolated_review["warnings"])

    no_connect_review = None
    read_black_detect_views = getattr(ocr, "read_box_black_detect_views", None)
    if (config.get("pin_recovery", {}) or {}).get("recover_no_connect_pins", False) and callable(read_black_detect_views):
        from .isolated_pin_review import review_isolated_output_pins
        no_connect_review = review_isolated_output_pins(
            official, rgb, y_origin, read_black_detect_views, getattr(detector, "pin_library", {}), add_only=True)
        warnings.extend(no_connect_review["warnings"])
        if no_connect_review["pins_added"]:
            topo_report["counts"]["pins"] = sum(len(group) for group in official["pins"].values())

    junction_pin_review = None
    if (config.get("pin_refinement", {}) or {}).get("junction_centres", False):
        from .pin_refinement import refine_output_junction_centres
        junction_pin_review = refine_output_junction_centres(
            official, rgb, y_origin,
            extended_search=(config.get("pin_refinement", {}) or {}).get("extended_junction_search", False))

    no_connect_point_review = None
    if (config.get("pin_refinement", {}) or {}).get("no_connect_centres", False):
        from .pin_refinement import refine_output_no_connect_centres
        no_connect_point_review = refine_output_no_connect_centres(official, rgb, y_origin)

    colour_contact_review = None
    if (config.get("pin_refinement", {}) or {}).get("colour_transitions", False):
        from .pin_refinement import refine_output_colour_transitions
        colour_contact_review = refine_output_colour_transitions(official, rgb, y_origin)

    final_wire_contacts = None
    if (config.get("wire_refinement", {}) or {}).get("final_ic_contacts", False):
        final_wire_contacts = refine_wire_endpoints(
            official, rgb, y_origin, wire_settings.get("ink_threshold", 60.0),
            component_types={"box"}, require_contact_colour=True, preserve_existing_contacts=True)

    no_connect_pruning = None
    if (config.get("topology_refinement", {}) or {}).get("prune_no_connect_singletons", False):
        from .isolated_pin_review import prune_no_connect_singletons
        official, no_connect_pruning = prune_no_connect_singletons(official, rgb, y_origin)
        topo_report["counts"]["nets"] = len(official["nets"])

    if (config.get("pin_recovery", {}) or {}).get("partial_visible_consensus", False):
        from .partial_pin_review import review_partial_output
        partial = review_partial_output(official, perception, detections, rgb, ocr, config, y_origin)
        pin_recovery["partial_review"] = partial
        warnings.extend(partial["warnings"])
        topo_report["counts"]["pins"] = sum(len(group) for group in official["pins"].values())
        topo_report["pin_attachments"].update(partial["pin_attachments"])

    if large_bank_review:
        from .large_pin_bank_review import recover_large_pin_banks
        from .partial_pin_review import review_partial_output
        large_review = review_partial_output(official, perception, detections, rgb, ocr, config, y_origin,
                                            recovery=recover_large_pin_banks, use_output_boxes=True)
        pin_recovery['large_bank_review'] = large_review
        warnings.extend(large_review['warnings'])
        warnings.append(dict(type='large_bank_stage_audit', detail=large_review))
        topo_report['counts']['pins'] = sum(len(group) for group in official['pins'].values())
        topo_report['pin_attachments'].update(large_review['pin_attachments'])

    final_capacitor_contacts = None
    if (config.get("wire_refinement", {}) or {}).get("final_capacitor_contacts", False):
        final_capacitor_contacts = refine_wire_endpoints(
            official, rgb, y_origin, wire_settings.get("ink_threshold", 60.0),
            component_types={"c"}, require_contact_colour=True,
            preserve_existing_contacts=True, axis_tolerance=3)

    terminal_marker_review = None
    if (config.get("topology_refinement", {}) or {}).get("prune_marked_terminals", False):
        from .terminal_marker_review import prune_marked_terminal_singletons
        official, terminal_marker_review = prune_marked_terminal_singletons(official, rgb, y_origin)
        topo_report["counts"]["nets"] = len(official["nets"])

    stable_neutral_terminal_review = None
    stable_neutral_enabled = (config.get('topology_refinement', {}) or {}).get(
        'stable_neutral_terminals', False)
    if type(stable_neutral_enabled) is not bool:
        raise ValueError('stable_neutral_terminals must be boolean')
    if stable_neutral_enabled:
        if terminal_marker_review is None:
            raise ValueError('Stable neutral terminal review requires strict marker review')
        from .stable_neutral_terminal import prune_stable_terminal_singletons
        official, stable_neutral_terminal_review = prune_stable_terminal_singletons(
            official, rgb, y_origin)
        topo_report['counts']['nets'] = len(official['nets'])

    red_axis_review = None
    if (config.get("pin_refinement", {}) or {}).get("red_lead_axes", False):
        from .red_axis_review import refine_red_lead_axes
        red_axis_review = refine_red_lead_axes(official, rgb, y_origin)

    direct_contact_review = None
    if (config.get("topology_refinement", {}) or {}).get("join_direct_power_contacts", False):
        from .direct_contact_review import join_direct_power_contacts
        official, direct_contact_review = join_direct_power_contacts(official, rgb, y_origin)
        topo_report["counts"]["nets"] = len(official["nets"])

    final_box_branch_cuts = None
    if (config.get("wire_refinement", {}) or {}).get("final_box_branches", False):
        final_box_branch_cuts = split_visible_symbol_branches(
            official, rgb, y_origin, wire_settings.get("ink_threshold", 60.0), component_types={"box"})

    final_box_leads_trimmed = None
    if (config.get("wire_refinement", {}) or {}).get("final_box_lead_trimming", False):
        final_box_leads_trimmed = refine_wire_endpoints(
            official, rgb, y_origin, wire_settings.get("ink_threshold", 60.0),
            component_types={"box"}, require_contact_colour=True,
            preserve_existing_contacts=True, trim_box_leads=True)

    short_wire_review = None
    owned_pin_roles = (config.get('wire_refinement', {}) or {}).get('owned_pin_colour_roles', False)
    if type(owned_pin_roles) is not bool:
        raise ValueError('owned_pin_colour_roles must be boolean')
    if owned_pin_roles and not (config.get('wire_refinement', {}) or {}).get('restore_short_connectors', False):
        raise ValueError('Owned pin colour roles require short connector restoration')
    if owned_pin_roles and not (config.get('wire_refinement', {}) or {}).get('junction_colour_roles', False):
        raise ValueError('Owned pin colour roles require junction colour roles')
    owned_frame_contacts=(config.get('wire_refinement',{}) or {}).get('owned_frame_contacts',False)
    if type(owned_frame_contacts) is not bool or (owned_frame_contacts and not owned_pin_roles):
        raise ValueError('Owned frame contacts require boolean mode and owned pin colour roles')
    owned_pin_bends=(config.get('wire_refinement',{}) or {}).get('owned_pin_bends',False)
    if type(owned_pin_bends) is not bool or (owned_pin_bends and not owned_pin_roles):
        raise ValueError('Owned pin bends require boolean mode and owned pin colour roles')
    if (config.get("wire_refinement", {}) or {}).get("restore_short_connectors", False):
        from .short_wire_review import restore_short_connectors
        official, short_wire_review = restore_short_connectors(
            official, rgb, perception["connectors"], y_origin,
            wire_settings.get("min_segment_length", 32),
            junction_colour_roles=(config.get("wire_refinement", {}) or {}).get(
                "junction_colour_roles", False))

    moved_pin_contacts = None
    if (config.get("topology_refinement", {}) or {}).get("reconcile_moved_pin_contacts", False):
        from .pin_attachment_review import reconcile_moved_pin_contacts
        official, moved_pin_contacts = reconcile_moved_pin_contacts(official, perception, rgb, y_origin)
        topo_report["counts"]["nets"] = len(official["nets"])
        for join in moved_pin_contacts["joins"]:
            topo_report["pin_attachments"][join["pin"]] = "late_contact"

    capacitor_contacts = None
    if (config.get("topology_refinement", {}) or {}).get("recover_capacitor_contacts", False):
        from .capacitor_contact_review import recover_capacitor_contacts
        official, capacitor_contacts = recover_capacitor_contacts(
            official, rgb, y_origin, junctions=perception["junctions"])
        topo_report["counts"]["nets"] = len(official["nets"])
        for join in capacitor_contacts["joins"]:
            topo_report["pin_attachments"][join["pin"]] = "image_contact"

    visible_pin_incidence = None
    terminal_pairs_enabled = (config.get("topology_refinement", {}) or {}).get("revalidate_terminal_pairs", False)
    require(not terminal_pairs_enabled or (config.get("topology_refinement", {}) or {}).get(
        "revalidate_visible_pin_incidence", False), "Terminal pairs require visible pin incidence review")
    if (config.get("topology_refinement", {}) or {}).get("revalidate_visible_pin_incidence", False):
        from .pin_incidence_review import revalidate_pin_incidence
        official, visible_pin_incidence = revalidate_pin_incidence(
            official, rgb, y_origin, junctions=perception["junctions"],
            include_terminal_targets=terminal_pairs_enabled)
        topo_report["counts"]["nets"] = len(official["nets"])
        for join in visible_pin_incidence["joins"]:
            topo_report["pin_attachments"][join["pin"]] = "revalidated_visible_incidence"
        for pair in visible_pin_incidence.get("terminal_pairs", []):
            for ref in pair["pins"]:
                topo_report["pin_attachments"][ref] = "observed_terminal_pair"

    unowned_incidence = None
    if (config.get("topology_refinement", {}) or {}).get("recover_unowned_ic_incidence", False):
        from .unowned_pin_incidence import recover_unowned_ic_incidence
        official, unowned_incidence = recover_unowned_ic_incidence(
            official, rgb, y_origin, junctions=perception["junctions"])
        for entry in unowned_incidence["attached"]:
            topo_report["pin_attachments"][entry["pin"]] = "observed_unowned_incidence"

    moved_member_review = None
    if (config.get("topology_refinement", {}) or {}).get("reassign_moved_members", False):
        from .moved_member_review import reassign_moved_members
        official, moved_member_review = reassign_moved_members(official, perception, rgb, y_origin)
        for entry in moved_member_review["moves"]:
            topo_report["pin_attachments"][entry["pin"]] = "observed_moved_member"

    led_output_boxes = None
    if (config.get("output_refinement", {}) or {}).get("led_cluster_boxes", False):
        from .led_output_review import refine_led_output_boxes
        measured_symbols = {u['component'] for u in (owned_led_review or {}).get('updates', [])
                            if u['component'] in (owned_led_review or {}).get('committed', [])
                            and u['evidence'].get('symbol_bbox')}
        assignments = [{"component": item["designator"], "cluster": item["image_cluster"]}
                       for item in detections if item.get("type") == "led" and item.get("image_cluster")
                       and item['designator'] not in measured_symbols]
        official, led_output_boxes = refine_led_output_boxes(official, assignments, y_origin)

    triangle_edge_review = None
    if (config.get("wire_refinement", {}) or {}).get("project_triangle_contact_edges", False):
        require(triangle_ground_review is not None and triangle_contact_review is not None,
                "Contact edge projection requires current ground/contact evidence")
        from .triangle_edge_projection import project_triangle_contact_edges
        official, triangle_edge_review = project_triangle_contact_edges(
            official, perception, triangle_ground_review, triangle_contact_review, rgb, topo_settings)

    report = {
        "case_size": [int(width), int(height)],
        "visible_ic_pin_recovery": pin_recovery,
        "wires": wire_report,
        "identity_selection": identity_selection,
        "duplicate_reference_review": duplicate_reference_review,
        "counts": topo_report["counts"],
        "pin_attachments": topo_report["pin_attachments"],
        "crossings": topo_report["crossings"],
        "warnings": warnings + topo_report["warnings"],
        "limits": topo_report["limits"],
    }
    if passive_value_review is not None:
        report["passive_value_review"] = passive_value_review
    if owned_capacitor_review is not None:
        report["owned_capacitor_review"] = owned_capacitor_review
    if open_connector_review is not None:
        report["open_connector_review"] = open_connector_review
    if named_socket_review is not None:
        report['named_socket_arrays']=named_socket_review
    if closed_connector_review is not None:
        report['closed_dualrow_connectors']=closed_connector_review
    if plain_connector_review is not None:
        report['plain_dualrow_connectors']=plain_connector_review
    if interior_connector_review is not None:
        report['interior_dualrow_connectors']=interior_connector_review
    if owned_conductor_review is not None:
        report['owned_conductor_ink']=owned_conductor_review
    if observed_passive_review is not None:
        report['observed_chromatic_passives']=observed_passive_review
    if observed_voltage_review is not None:
        report['observed_prefix_voltages']=observed_voltage_review
    if filled_port_review is not None:
        report['observed_filled_ports']=filled_port_review
    if split_diode_review is not None:
        report['split_hollow_diodes']=split_diode_review
    if triangle_ic_review is not None:
        report['triangle_ic_recovery']=triangle_ic_review
    if marked_cap_review is not None:
        report['marked_neutral_capacitors']=marked_cap_review
    if literal_ground_review is not None:
        report['literal_triangle_grounds']=literal_ground_review
    if triangle_ground_review is not None:
        report["triangle_ground_review"] = triangle_ground_review
    if triangle_contact_review is not None:
        report["triangle_contact_review"] = triangle_contact_review
    if triangle_edge_review is not None:
        report["triangle_edge_review"] = triangle_edge_review
    if visible_pin_incidence is not None:
        report["visible_pin_incidence"] = visible_pin_incidence
    if unowned_incidence is not None:
        report["unowned_pin_incidence"] = unowned_incidence
    if designator_span_review is not None:
        report['designator_span_review']=designator_span_review
    if image_first_cap_review is not None:
        report['image_first_capacitors']=image_first_cap_review
    if moved_member_review is not None:
        report["moved_member_review"] = moved_member_review
    if ic_model_review is not None:
        report["ic_model_review"] = ic_model_review
    if triangle_body_rescan is not None:
        report["triangle_body_rescan"] = triangle_body_rescan
    if axial_body_review is not None:
        report["axial_body_barrier"] = axial_body_review
    if unowned_body_review is not None:
        report['unowned_axial_body_barrier'] = unowned_body_review
    if size is not None:
        require(finite(size) and size > 0, "size 必须为有限正数")
        report["preview_scale"] = size
    if isolated_review is not None:
        report["isolated_number_review"] = isolated_review
    if no_connect_review is not None:
        report["no_connect_pin_review"] = no_connect_review
    if no_connect_point_review is not None:
        report["no_connect_point_review"] = no_connect_point_review
    if no_connect_pruning is not None:
        report["no_connect_net_pruning"] = no_connect_pruning
    if junction_pin_review is not None:
        report["junction_pin_review"] = junction_pin_review
    if final_wire_contacts is not None:
        report["final_ic_wire_contacts_moved"] = final_wire_contacts
    if final_capacitor_contacts is not None:
        report["final_capacitor_wire_contacts_moved"] = final_capacitor_contacts
    if terminal_marker_review is not None:
        report["terminal_marker_review"] = terminal_marker_review
    if stable_neutral_terminal_review is not None:
        report['stable_neutral_terminal_review'] = stable_neutral_terminal_review
    if direct_contact_review is not None:
        report["direct_contact_review"] = direct_contact_review
    if red_axis_review is not None:
        report["red_axis_review"] = red_axis_review
    if final_box_branch_cuts is not None:
        report["final_box_branch_cuts"] = final_box_branch_cuts
    if final_box_leads_trimmed is not None:
        report["final_box_leads_trimmed"] = final_box_leads_trimmed
    if short_wire_review is not None:
        report["short_wire_review"] = short_wire_review
    if moved_pin_contacts is not None:
        report["moved_pin_contact_review"] = moved_pin_contacts
    if ground_anchor_review is not None:
        report["ground_anchor_review"] = ground_anchor_review
    if capacitor_contacts is not None:
        report["capacitor_contact_review"] = capacitor_contacts
    if led_output_boxes is not None:
        report["led_output_boxes"] = led_output_boxes
    if owned_led_review is not None:
        report["owned_led_review"] = owned_led_review
    if resistor_contact_review is not None:
        report["resistor_contact_review"] = resistor_contact_review
    if coil_contact_review is not None:
        report["coil_contact_review"] = coil_contact_review
    if diode_contact_review is not None:
        report["diode_contact_review"] = diode_contact_review
    if diode_body_review is not None:
        report["diode_body_barrier_review"] = diode_body_review
    if capacitor_geometry_review is not None:
        report["capacitor_geometry_review"] = capacitor_geometry_review
    if getattr(detector, "port_ownership_review", None) is not None:
        report["port_ownership_review"] = detector.port_ownership_review
    if getattr(detector, "small_owned_resistor_review", None) is not None:
        report["small_owned_resistor_review"] = detector.small_owned_resistor_review
    if getattr(detector, "power_text_review", None) is not None:
        report["power_text_review"] = detector.power_text_review
    if oriented_resistor_review is not None:
        report["oriented_resistor_review"] = oriented_resistor_review
    if small_resistor_value_review is not None:
        report["small_resistor_value_review"] = small_resistor_value_review
    if power_options:
        report["voltage_body_boxes"] = [{"component": item["designator"], **item["voltage_body_evidence"]}
                                        for item in detections if item.get("voltage_body_evidence")]
    if colour_contact_review is not None:
        report["colour_contact_review"] = colour_contact_review
    if (config.get("model_recovery", {}) or {}).get("named_power_from_rotations", False):
        require((config.get("ocr", {}) or {}).get("collect_named_power_rotations", False),
                "Named power recovery requires current rotation evidence")
        from .named_power_recovery import recover_named_power
        official, named_power_review = recover_named_power(official, rgb, y_origin,
            getattr(ocr, "named_power_rotation_evidence", None), junctions=perception["junctions"])
        report["named_power_review"] = named_power_review
        report["counts"]["components"] = len(official["components"])
        report["counts"]["pins"] = sum(len(g) for g in official["pins"].values())
        for entry in named_power_review["added"]:
            report["pin_attachments"][entry["component"] + ".1"] = "observed_named_power"
    if (config.get("output_refinement", {}) or {}).get("colour_role_wires", False):
        from .colour_role_wires import trim_colour_role_wires
        official, report["colour_role_wires"] = trim_colour_role_wires(
            official, rgb, y_origin,
            min_segment_length=wire_settings.get("min_segment_length", 0),
            owned_unsupported_tails=(config.get("output_refinement", {}) or {}).get(
                "owned_unsupported_wire_tails", False),
            measured_ic_raster_slots=(config.get("output_refinement", {}) or {}).get(
                "measured_ic_raster_slots", False))
    if (config.get("output_refinement", {}) or {}).get("green_wire_supplement", False):
        from .green_wire_supplement import supplement_green_wires
        official, report["green_wire_supplement"] = supplement_green_wires(
            official, rgb, y_origin, junctions=perception["junctions"], texts=texts,
            raster_slots=(config.get('output_refinement',{}) or {}).get('green_supplement_raster_slots',False),
            straight_regions=(config.get('output_refinement',{}) or {}).get('green_supplement_straight_regions',False),
            resistor_anchors=(config.get('output_refinement',{}) or {}).get('green_supplement_resistor_anchors',False),
            measured_junctions=(config.get('output_refinement',{}) or {}).get('green_supplement_measured_junctions',False))
        report["emitted_edge_count"] = sum(len(n["edges"]) for n in official["nets"].values())
    direct_passive_paths=(config.get('output_refinement',{}) or {}).get('direct_passive_pixel_paths',False)
    require(type(direct_passive_paths) is bool,'Direct passive pixel paths require boolean opt-in')
    direct_ic_leads=(config.get('output_refinement',{}) or {}).get('direct_passive_complete_ic_leads',False)
    direct_power_arrows=(config.get('output_refinement',{}) or {}).get('direct_passive_power_arrows',False)
    require(type(direct_power_arrows) is bool,'Complete power arrows require boolean opt-in')
    require(not direct_power_arrows or direct_passive_paths,'Power arrow paths require direct passive pixel paths')
    require(type(direct_ic_leads) is bool,'Complete IC leads require boolean opt-in')
    require(not direct_ic_leads or direct_passive_paths,'Complete IC leads require direct passive pixel paths')
    require(not direct_ic_leads or (config.get('output_refinement',{}) or {}).get('green_wire_supplement',False),
            'Complete IC paths require verified green geometry emission')
    require(not direct_ic_leads or (config.get('output_refinement',{}) or {}).get('green_supplement_measured_junctions',False),
            'Complete IC paths require measured green junction geometry')
    if direct_passive_paths:
        from .direct_passive_paths import join_direct_passive_paths
        official,path_review=join_direct_passive_paths(official,rgb,y_origin,junctions=perception['junctions'],ic_leads=direct_ic_leads,power_arrows=direct_power_arrows)
        report['warnings'].append(dict(type='direct_passive_pixel_path_audit',detail=path_review))
        report['direct_passive_pixel_paths']=path_review
        if any(p.get('geometry_deferred') for p in path_review['joins']):
            official,post_path_review=supplement_green_wires(
                official,rgb,y_origin,junctions=perception['junctions'],texts=texts,
                raster_slots=(config.get('output_refinement',{}) or {}).get('green_supplement_raster_slots',False),
                straight_regions=(config.get('output_refinement',{}) or {}).get('green_supplement_straight_regions',False),
                resistor_anchors=(config.get('output_refinement',{}) or {}).get('green_supplement_resistor_anchors',False),
                measured_junctions=(config.get('output_refinement',{}) or {}).get('green_supplement_measured_junctions',False))
            report['post_path_green_wire_supplement']=post_path_review
            report['warnings'].append(dict(type='post_path_green_wire_supplement',detail=post_path_review))
            report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
    if (config.get("model_recovery", {}) or {}).get("node_attached_power", False):
        from .node_attached_power import recover_node_attached_power
        official, report["node_attached_power"] = recover_node_attached_power(
            official, rgb, y_origin, getattr(ocr, "recognize_symbol_views", None),
            junctions=perception["junctions"])
        report["counts"]["components"] = len(official["components"])
        report["counts"]["pins"] = sum(len(g) for g in official["pins"].values())
        for entry in report["node_attached_power"]["added"]:
            report["pin_attachments"][entry["component"] + ".1"] = "observed_node_attached_power"
    if (config.get("model_recovery", {}) or {}).get("pin_number_identity", False):
        from .pin_number_identity import review_pin_number_identities
        official, report["pin_number_identity"] = review_pin_number_identities(
            official, rgb, y_origin, getattr(ocr, "recognize_symbol_views", None))
        for change in report["pin_number_identity"]["changes"]:
            old_ref = change["component"] + "." + change["old"]
            new_ref = change["component"] + "." + change["number"]
            report["pin_attachments"].pop(old_ref, None)
            report["pin_attachments"][new_ref] = "observed_joint_number_name"
    if (config.get("output_refinement", {}) or {}).get("marked_port_singletons", False):
        from .terminal_marker_review import prune_marked_port_singletons
        official, report["marked_port_singletons"] = prune_marked_port_singletons(official, rgb, y_origin)
        report["counts"]["nets"] = len(official["nets"])
    if (config.get("output_refinement", {}) or {}).get("withdraw_marked_nc_members", False):
        from .terminal_nc_review import withdraw_marked_members
        official, report["withdraw_marked_nc_members"] = withdraw_marked_members(official, rgb, y_origin)
        for entry in report["withdraw_marked_nc_members"]["withdrawn"]:
            report["pin_attachments"][entry["pin"]] = "observed_no_connect"
    if (config.get("output_refinement", {}) or {}).get("ground_text_bridges", False):
        from .ground_text_bridge import recover_ground_text_bridges
        official, report["ground_text_bridges"] = recover_ground_text_bridges(
            official, rgb, y_origin, texts=texts, junctions=perception["junctions"])
        report["counts"]["nets"] = len(official["nets"])
        report["emitted_edge_count"] = sum(len(n["edges"]) for n in official["nets"].values())
        for entry in report["ground_text_bridges"]["merges"]:
            report["pin_attachments"][entry["pin"]] = "observed_typed_occlusion"
    if (config.get("output_refinement", {}) or {}).get("shared_ground_terminals", False):
        from .shared_ground_terminal import recover_shared_ground_terminals
        official, report["shared_ground_terminals"] = recover_shared_ground_terminals(
            official, rgb, y_origin, junctions=perception["junctions"])
        report["counts"]["nets"] = len(official["nets"])
        for entry in report["shared_ground_terminals"]["changes"]:
            report["pin_attachments"][entry["pin"]] = "observed_shared_ground_terminal"
    if (config.get("output_refinement", {}) or {}).get("measured_led_extents", False):
        from .led_extent_review import review_led_extents
        official, report["measured_led_extents"] = review_led_extents(official, rgb, y_origin)
    if (config.get("output_refinement", {}) or {}).get("late_owned_wire_contacts", False):
        from .late_owned_wire_contacts import trim_late_owned_wire_contacts
        official, report["late_owned_wire_contacts"] = trim_late_owned_wire_contacts(
            official, rgb, y_origin, junctions=perception["junctions"])
    if (config.get("output_refinement", {}) or {}).get("measured_ground_contacts", False):
        from .measured_ground_contacts import refine_measured_ground_contacts
        official, report["measured_ground_contacts"] = refine_measured_ground_contacts(
            official, rgb, y_origin, junctions=perception["junctions"])
    if (config.get("output_refinement", {}) or {}).get("visible_port_contacts", False):
        from .net_ports import refine_visible_port_contacts
        official, report["visible_port_contacts"] = refine_visible_port_contacts(
            official, rgb, y_origin, junctions=perception["junctions"])
    if (config.get("output_refinement", {}) or {}).get("owned_capacitor_lead_emission", False):
        from .component_lead_emission import suppress_owned_capacitor_leads
        official, report["owned_capacitor_lead_emission"] = suppress_owned_capacitor_leads(
            official, rgb, y_origin, junctions=perception["junctions"])
    if (config.get("output_refinement", {}) or {}).get("direct_grounded_resistors", False):
        from .direct_contact_review import join_direct_power_contacts
        official, report["direct_grounded_resistors"] = join_direct_power_contacts(
            official, rgb, y_origin, source_type="r", junctions=perception["junctions"])
    if (config.get("output_refinement", {}) or {}).get("partial_capacitor_contacts", False):
        from .capacitor_contact_review import recover_capacitor_contacts
        official, report["partial_capacitor_contacts"] = recover_capacitor_contacts(
            official, rgb, y_origin, junctions=perception["junctions"], partial_owned_contact=True)
    if (config.get("output_refinement", {}) or {}).get("measured_zigzag_contacts", False):
        from .zigzag_contact_review import refine_zigzag_contacts
        official, report["measured_zigzag_contacts"] = refine_zigzag_contacts(
            official, rgb, y_origin, junctions=perception["junctions"])
    cap_owned_endpoints=(config.get('output_refinement',{}) or {}).get('capacitor_owned_pin_endpoints',False)
    if type(cap_owned_endpoints) is not bool:
        raise ValueError('Capacitor owned pin endpoint mode must be boolean')
    if cap_owned_endpoints and not (config.get('output_refinement',{}) or {}).get('capacitor_terminal_emission',False):
        raise ValueError('Capacitor owned endpoints require capacitor terminal emission')
    shared_passive_emission=(config.get('output_refinement',{}) or {}).get('shared_passive_terminal_emission',False)
    if type(shared_passive_emission) is not bool:
        raise ValueError('Shared passive terminal emission mode must be boolean')
    if shared_passive_emission and not cap_owned_endpoints:
        raise ValueError('Shared passive terminal emission requires owned capacitor endpoints')
    if (config.get("output_refinement", {}) or {}).get("capacitor_terminal_emission", False):
        from .component_lead_emission import suppress_owned_capacitor_leads
        official, report["capacitor_terminal_emission"] = suppress_owned_capacitor_leads(
            official, rgb, y_origin, junctions=perception["junctions"],
            plate_join_flare=True, terminal_contacts=True,
            **({'owned_pin_endpoints':True} if cap_owned_endpoints else {}),
            **({'shared_passive_terminals':True} if shared_passive_emission else {}))
    final_ic_contacts=(config.get('output_refinement',{}) or {}).get('final_measured_ic_wire_contacts',False)
    require(type(final_ic_contacts) is bool,'Final measured IC wire contacts require boolean opt-in')
    dark_owned_emission=(config.get('output_refinement',{}) or {}).get('dark_owned_lead_emission',False)
    if type(dark_owned_emission) is not bool:
        raise ValueError('Dark owned lead emission mode must be boolean')
    if dark_owned_emission and not final_ic_contacts:
        raise ValueError('Dark owned lead emission requires final measured IC contacts')
    if final_ic_contacts and not (config.get('output_refinement',{}) or {}).get('measured_ic_wire_contacts',False):
        raise ValueError('Final measured IC contacts require measured IC wire contacts')
    if (config.get("output_refinement", {}) or {}).get("measured_ic_wire_contacts", False) and not final_ic_contacts:
        from .late_owned_wire_contacts import trim_late_owned_wire_contacts
        official, report["measured_ic_wire_contacts"] = trim_late_owned_wire_contacts(
            official, rgb, y_origin, junctions=perception["junctions"], measured_lead_proposals=True)
        report['warnings'].append(dict(type='measured_ic_wire_contact_audit',
                                       detail=report['measured_ic_wire_contacts']))
    if (config.get("output_refinement", {}) or {}).get("owned_ground_stem_edges", False):
        from .measured_ground_contacts import refine_measured_ground_contacts
        official, report["owned_ground_stem_edges"] = refine_measured_ground_contacts(
            official, rgb, y_origin, junctions=perception["junctions"], trim_owned_stem_edges=True)
    if (config.get("output_refinement", {}) or {}).get("disk_wire_bridges", False):
        from .disk_wire_bridges import recover_disk_wire_bridges
        official, report["disk_wire_bridges"] = recover_disk_wire_bridges(
            official, rgb, y_origin, junctions=perception["junctions"],
            split_proven_trunks=(config.get("output_refinement", {}) or {}).get("split_proven_bridge_trunks", False))
        report["counts"]["nets"] = len(official["nets"])
        report["emitted_edge_count"] = sum(len(n["edges"]) for n in official["nets"].values())
    if (config.get("output_refinement", {}) or {}).get("withdraw_neutral_terminal_members", False):
        from .terminal_marker_review import withdraw_marked_terminal_members
        official, report["withdraw_neutral_terminal_members"] = withdraw_marked_terminal_members(
            official, rgb, y_origin, junctions=perception["junctions"])
        for entry in report["withdraw_neutral_terminal_members"]["withdrawn"]:
            report["pin_attachments"][entry["pin"]] = "observed_open_terminal"
    if (config.get("output_refinement", {}) or {}).get("measured_diode_contacts", False):
        from .measured_diode_contacts import refine_measured_diode_contacts
        official, report["measured_diode_contacts"] = refine_measured_diode_contacts(
            official, rgb, y_origin, junctions=perception["junctions"])
    if (config.get("output_refinement", {}) or {}).get("local_green_spans", False):
        from .local_green_spans import supplement_local_green_spans
        official, report["local_green_spans"] = supplement_local_green_spans(
            official, rgb, y_origin, junctions=perception["junctions"], texts=texts,
            rectangular_resistor_anchors=(config.get("output_refinement", {}) or {}).get("rectangular_resistor_anchors", False),
            measured_ic_tip_transitions=(config.get("output_refinement", {}) or {}).get("measured_ic_tip_transitions", False))
        report["emitted_edge_count"] = sum(len(n["edges"]) for n in official["nets"].values())
    repeated_numbers_enabled = (config.get("output_refinement", {}) or {}).get("repeated_terminal_numbers", False)
    require(isinstance(repeated_numbers_enabled, bool), "Repeated terminal numbers setting must be boolean")
    if repeated_numbers_enabled:
        from .repeated_terminal_numbers import recover_repeated_terminal_numbers
        official, report["repeated_terminal_numbers"] = recover_repeated_terminal_numbers(
            official, rgb, y_origin, getattr(ocr, "recognize_symbol_views", None),
            junctions=perception["junctions"])
        for entry in report["repeated_terminal_numbers"]["added"]:
            report["pin_attachments"][entry["component"]+"."+entry["number"]] = "observed_repeated_number"
        report["counts"]["pins"] = sum(len(group) for group in official["pins"].values())
    power_geometry_enabled = (config.get("output_refinement", {}) or {}).get("existing_node_power_geometry", False)
    require(isinstance(power_geometry_enabled, bool), "Existing power geometry setting must be boolean")
    if power_geometry_enabled:
        from .existing_power_geometry import refine_existing_power_geometry
        official, report["existing_node_power_geometry"] = refine_existing_power_geometry(
            official, rgb, y_origin, texts=texts, junctions=perception["junctions"])
    dark_leads_enabled = (config.get("output_refinement", {}) or {}).get("dark_lead_contacts", False)
    require(isinstance(dark_leads_enabled, bool), "Dark lead contact setting must be boolean")
    if dark_leads_enabled:
        from .dark_lead_contacts import refine_dark_lead_contacts
        official, report["dark_lead_contacts"] = refine_dark_lead_contacts(
            official, rgb, y_origin, junctions=perception["junctions"])
    resistor_leads_enabled = (config.get("output_refinement", {}) or {}).get("owned_resistor_lead_emission", False)
    require(isinstance(resistor_leads_enabled, bool), "Resistor lead emission setting must be boolean")
    if resistor_leads_enabled:
        from .resistor_lead_emission import trim_owned_resistor_leads
        official, report["owned_resistor_lead_emission"] = trim_owned_resistor_leads(
            official, rgb, y_origin, junctions=perception["junctions"])

    disk_branches_enabled = (config.get("output_refinement", {}) or {}).get("same_net_disk_branches", False)
    require(isinstance(disk_branches_enabled, bool), "Same-net disk branches setting must be boolean")
    if disk_branches_enabled:
        from .same_net_disk_branches import recover_same_net_disk_branches
        official, report["same_net_disk_branches"] = recover_same_net_disk_branches(
            official, rgb, y_origin, junctions=perception["junctions"])
        report["emitted_edge_count"] = sum(len(net["edges"]) for net in official["nets"].values())

    compound_stems_enabled = (config.get("output_refinement", {}) or {}).get("compound_ground_stem_emission", False)
    require(isinstance(compound_stems_enabled, bool), "Compound ground emission setting must be boolean")
    if compound_stems_enabled:
        from .compound_terminal_geometry import suppress_compound_ground_stems
        official, report["compound_ground_stem_emission"] = suppress_compound_ground_stems(
            official, rgb, y_origin, junctions=perception["junctions"])
        report["emitted_edge_count"] = sum(len(net["edges"]) for net in official["nets"].values())
    compact_markers=(config.get('output_refinement',{}) or {}).get('compact_ground_marker_contacts',False)
    require(type(compact_markers) is bool,'Compact ground marker setting must be boolean')
    if compact_markers:
        from .compound_terminal_geometry import refine_compact_ground_markers
        official,report['compact_ground_marker_contacts']=refine_compact_ground_markers(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(net['edges']) for net in official['nets'].values())
    triangle_boxes_enabled = (config.get("output_refinement", {}) or {}).get("measured_triangle_boxes", False)
    require(isinstance(triangle_boxes_enabled, bool), "Measured triangle boxes setting must be boolean")
    if triangle_boxes_enabled:
        from .triangle_box_review import refine_triangle_component_boxes
        official, report["measured_triangle_boxes"] = refine_triangle_component_boxes(
            official, rgb, y_origin, detections=detections, reader=getattr(ocr, "recognize_symbol_views", None))
    if attached_port_enabled:
        from .port_junction_geometry import refine_attached_port_junctions
        official, report["attached_port_junctions"] = refine_attached_port_junctions(
            official, rgb, y_origin, junctions=junctions)
    if axial_terminals_enabled:
        from .axial_terminal_geometry import refine_axial_terminals
        official, report["axial_terminal_contacts"] = refine_axial_terminals(
            official, rgb, y_origin, junctions=junctions)
    if isolated_power_enabled:
        from .isolated_power_contacts import refine_isolated_power_contacts
        official, report["isolated_power_contacts"] = refine_isolated_power_contacts(
            official, rgb, y_origin, junctions=junctions, allow_bar_join_flare=power_join_flare,
            allow_arrow_bodies=power_arrow_bodies)
    if missing_arrow_review is not None:
        report['missing_arrow_power_pins'] = missing_arrow_review
    if prewire_arrow_review is not None:
        report['prewire_arrow_power_pins'] = prewire_arrow_review
    if geometry_model_review is not None:
        report['geometry_modelled_boxes'] = geometry_model_review
    if amber_ports_enabled:
        from .amber_ports import recover_amber_ports
        official, report['amber_ports'] = recover_amber_ports(official, perception, rgb, ocr, topo_settings, y_origin,
            semantic_identifiers=port_identifier_semantics)
        report['warnings'].append(dict(type='amber_ports_stage_audit', detail=report['amber_ports']))
        report['counts'].update(components=len(official['components']),
            pins=sum(len(g) for g in official['pins'].values()), nets=len(official['nets']))
        report['emitted_edge_count'] = sum(len(n['edges']) for n in official['nets'].values())
    if measured_capacitor_contacts:
        from .passive_contact_evidence import refine_capacitor_contacts
        official, report['measured_capacitor_contacts'] = refine_capacitor_contacts(official, rgb, y_origin)
        report['warnings'].append(dict(type='measured_capacitor_stage_audit',
                                      detail=report['measured_capacitor_contacts']))
    if named_sockets:
        from .socket_net_recovery import connect_sockets
        official,report['socket_networks']=connect_sockets(official,rgb,detections,y_origin)
        report['counts']['nets']=len(official['nets'])
    if pin_context_enabled:
        from .pin_name_context_audit import audit_existing_pin_names
        report['pin_name_context'] = audit_existing_pin_names(official, pin_context_tables)
        report['warnings'].append(dict(type='pin_name_context_stage_audit', detail=report['pin_name_context']))
    ground_bar_emission=(config.get('output_refinement',{}) or {}).get('measured_ground_bar_emission',False)
    if not isinstance(ground_bar_emission,bool):
        raise ValueError('Measured ground bar emission mode must be boolean')
    if ground_bar_emission:
        from .ground_bar_emission import suppress_ground_bars
        official,report['measured_ground_bar_emission']=suppress_ground_bars(official,rgb,y_origin)
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='ground_bar_emission_audit',detail=report['measured_ground_bar_emission']))
    junction_branches = (config.get('output_refinement', {}) or {}).get('proven_junction_branches', False)
    if not isinstance(junction_branches, bool):
        raise ValueError('Proven junction branch mode must be boolean')
    if junction_branches:
        from .junction_branch_geometry import split_proven_junction_branches
        official, changes = split_proven_junction_branches(official, rgb, y_origin)
        report['proven_junction_branches'] = {'changes': changes}
        report['emitted_edge_count'] = sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='proven_junction_branches_audit', detail=report['proven_junction_branches']))
    missing_branches = (config.get('output_refinement', {}) or {}).get('missing_junction_branches', False)
    chromatic_arms = (config.get('output_refinement', {}) or {}).get('chromatic_junction_arms', False)
    if not isinstance(chromatic_arms, bool):
        raise ValueError('Chromatic junction arm mode must be boolean')
    if chromatic_arms and not missing_branches:
        raise ValueError('Chromatic junction arms require missing junction branch mode')
    if not isinstance(missing_branches, bool):
        raise ValueError('Missing junction branch mode must be boolean')
    if missing_branches:
        if not junction_branches:
            raise ValueError('Missing junction branches require proven junction branch mode')
        from .missing_junction_branch_geometry import recover_missing_junction_branches
        official, changes = recover_missing_junction_branches(
            official, rgb, y_origin, include_chromatic_arms=chromatic_arms)
        report['missing_junction_branches'] = {'changes': changes}
        report['emitted_edge_count'] = sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='missing_junction_branches_audit', detail=report['missing_junction_branches']))
    if pixel_output_mode and observed_conductor_mask is not None:
        from .pixel_network_output import apply_pixel_network_output
        official,pixel_output_review=apply_pixel_network_output(
            official,detections,rgb,observed_conductor_mask,y_origin)
        report['pixel_branch_output']=pixel_output_review
        report['counts']['nets']=len(official['nets'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())

    terminal_paths_mode=(config.get('wire_refinement',{}) or {}).get('terminal_junction_paths',False)
    if type(terminal_paths_mode) is not bool:raise ValueError('Terminal junction paths must be boolean')
    if terminal_paths_mode:
        from .terminal_junction_paths import restore_terminal_junction_edges
        official,terminal_paths_review=restore_terminal_junction_edges(official,rgb,y_origin)
        report['terminal_junction_paths']=terminal_paths_review
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
    disk_rim_mode=(config.get('wire_refinement',{}) or {}).get('disk_rim_endpoints',False)
    if type(disk_rim_mode) is not bool:raise ValueError('Disk rim endpoints must be boolean')
    if disk_rim_mode:
        from .disk_rim_endpoints import restore_disk_rim_endpoints
        official,disk_rim_review=restore_disk_rim_endpoints(official,rgb,y_origin)
        report['disk_rim_endpoints']=disk_rim_review
    if final_ic_contacts:
        from .late_owned_wire_contacts import trim_late_owned_wire_contacts
        official,report['measured_ic_wire_contacts']=trim_late_owned_wire_contacts(
            official,rgb,y_origin,junctions=perception['junctions'],measured_lead_proposals=True,
            **({'dark_lead_proposals':True} if dark_owned_emission else {}))
        report['warnings'].append(dict(type='measured_ic_wire_contact_audit',
                                       detail=report['measured_ic_wire_contacts']))
    if owned_pin_roles:
        from .owned_short_wire_evidence import restore_owned_short_connectors
        contact_frames=[]
        if owned_frame_contacts:
            for warning in report['warnings']:
                if warning.get('type')!='owned_complete_frame_barrier_audit':continue
                detail=warning.get('detail',{})
                contact_frames.extend(p for p in detail.get('proofs',[])
                                      if p.get('component') in detail.get('committed',[]))
        official,report['owned_pin_short_wire_review']=restore_owned_short_connectors(
            official,rgb,perception['connectors'],y_origin,
            **({'owned_frames':contact_frames} if owned_frame_contacts else {}),
            **({'owned_pin_bends':True} if owned_pin_bends else {}))
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='owned_pin_short_wire_audit',
                                      detail=report['owned_pin_short_wire_review']))
    junction_led_emission=(config.get('output_refinement',{}) or {}).get('junction_led_lead_emission',False)
    if type(junction_led_emission) is not bool:
        raise ValueError('Junction LED lead emission mode must be boolean')
    if junction_led_emission:
        from .junction_led_lead_emission import suppress_junction_led_leads
        official,report['junction_led_lead_emission']=suppress_junction_led_leads(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='junction_led_lead_audit',detail=report['junction_led_lead_emission']))
    polar_ground_emission=(config.get('output_refinement',{}) or {}).get('polar_ground_lead_emission',False)
    if type(polar_ground_emission) is not bool:
        raise ValueError('Polar ground lead emission mode must be boolean')
    if polar_ground_emission:
        from .polar_ground_lead_emission import suppress_polar_ground_leads
        official,report['polar_ground_lead_emission']=suppress_polar_ground_leads(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='polar_ground_lead_audit',detail=report['polar_ground_lead_emission']))
    ground_bar_contacts=(config.get('output_refinement',{}) or {}).get('owned_ground_bar_contacts',False)
    if type(ground_bar_contacts) is not bool or (ground_bar_contacts and not (config.get('output_refinement',{}) or {}).get('owned_ground_stem_edges',False)):
        raise ValueError('Owned ground bar contacts require boolean mode and owned ground stem edges')
    if ground_bar_contacts:
        from .measured_ground_contacts import refine_measured_ground_contacts
        official,report['owned_ground_bar_contacts']=refine_measured_ground_contacts(
            official,rgb,y_origin,junctions=perception['junctions'],
            trim_owned_stem_edges=True,observed_bar_contacts=True)
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='owned_ground_bar_contact_audit',detail=report['owned_ground_bar_contacts']))
    green_voltage_contacts=(config.get('output_refinement',{}) or {}).get('measured_green_voltage_contacts',False)
    if type(green_voltage_contacts) is not bool or (green_voltage_contacts and not isolated_power_enabled):
        raise ValueError('Measured green voltage contacts require boolean mode and isolated power contacts')
    if green_voltage_contacts:
        from .isolated_power_contacts import refine_isolated_power_contacts
        official,report['measured_green_voltage_contacts']=refine_isolated_power_contacts(
            official,rgb,y_origin,junctions=perception['junctions'],
            allow_bar_join_flare=power_join_flare,measured_green_contacts=True)
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='measured_green_voltage_contact_audit',detail=report['measured_green_voltage_contacts']))
    owned_bend_geometry=(config.get('output_refinement',{}) or {}).get('owned_wire_bend_geometry',False)
    if type(owned_bend_geometry) is not bool or (owned_bend_geometry and not owned_pin_bends):
        raise ValueError('Owned wire bend geometry requires boolean mode and owned pin bends')
    if owned_bend_geometry:
        from .owned_bend_geometry import restore_owned_wire_bends
        official,report['owned_wire_bend_geometry']=restore_owned_wire_bends(
            official,rgb,perception['wires'],y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='owned_wire_bend_geometry_audit',detail=report['owned_wire_bend_geometry']))
    coil_neck_wires=(config.get('output_refinement',{}) or {}).get('owned_coil_neck_wires',False)
    if type(coil_neck_wires) is not bool or (coil_neck_wires and not coil_junction_necks):
        raise ValueError('Owned coil neck wires require boolean mode and complete coil junction neck contacts')
    if coil_neck_wires:
        from .coil_neck_wire_emission import restore_owned_coil_neck_wires
        official,report['owned_coil_neck_wires']=restore_owned_coil_neck_wires(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='owned_coil_neck_wire_audit',detail=report['owned_coil_neck_wires']))
    coil_wire_endpoints=(config.get('output_refinement',{}) or {}).get('measured_coil_wire_endpoints',False)
    if type(coil_wire_endpoints) is not bool:
        raise ValueError('Measured coil wire endpoints require boolean mode')
    if coil_wire_endpoints:
        from .coil_wire_endpoint_evidence import restore_coil_wire_endpoints
        official,report['measured_coil_wire_endpoints']=restore_coil_wire_endpoints(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['warnings'].append(dict(type='measured_coil_wire_endpoint_audit',
                                       detail=report['measured_coil_wire_endpoints']))
    paired_node_wires=(config.get('output_refinement',{}) or {}).get('paired_node_wires',False)
    if type(paired_node_wires) is not bool:
        raise ValueError('Paired-node wires require boolean mode')
    if paired_node_wires:
        from .paired_node_wire_evidence import restore_paired_node_wires
        official,report['paired_node_wires']=restore_paired_node_wires(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='paired_node_wire_audit',detail=report['paired_node_wires']))
    coil_node_wires=(config.get('output_refinement',{}) or {}).get('measured_coil_node_wires',False)
    if type(coil_node_wires) is not bool:
        raise ValueError('Measured coil-node wires require boolean mode')
    if coil_node_wires:
        from .coil_node_wire_evidence import restore_coil_node_wires
        official,report['measured_coil_node_wires']=restore_coil_node_wires(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='measured_coil_node_wire_audit',detail=report['measured_coil_node_wires']))
    terminal_bend_wires=(config.get('output_refinement',{}) or {}).get('measured_terminal_bend_wires',False)
    if type(terminal_bend_wires) is not bool:
        raise ValueError('Measured terminal-bend wires require boolean mode')
    if terminal_bend_wires:
        from .owned_terminal_bend_wires import restore_owned_terminal_bend_wires
        official,report['measured_terminal_bend_wires']=restore_owned_terminal_bend_wires(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='measured_terminal_bend_wire_audit',detail=report['measured_terminal_bend_wires']))
    outlined_port_wires=(config.get('output_refinement',{}) or {}).get('outlined_port_wires',False)
    if type(outlined_port_wires) is not bool:
        raise ValueError('Outlined-port wires require boolean mode')
    if outlined_port_wires:
        from .outlined_port_wire_evidence import restore_outlined_port_wires
        official,report['outlined_port_wires']=restore_outlined_port_wires(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='outlined_port_wire_audit',detail=report['outlined_port_wires']))
    polar_node_leads=(config.get('output_refinement',{}) or {}).get('polar_node_lead_emission',False)
    if type(polar_node_leads) is not bool:
        raise ValueError('Polar-node lead emission requires boolean mode')
    if polar_node_leads:
        from .polar_node_lead_emission import suppress_polar_node_leads
        official,report['polar_node_lead_emission']=suppress_polar_node_leads(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='polar_node_lead_emission_audit',detail=report['polar_node_lead_emission']))
    direct_ic_ground_leads=(config.get('output_refinement',{}) or {}).get('direct_ic_ground_lead_emission',False)
    if type(direct_ic_ground_leads) is not bool:
        raise ValueError('Direct IC/GND lead emission requires boolean mode')
    if direct_ic_ground_leads:
        from .direct_ic_ground_lead_emission import suppress_direct_ic_ground_leads
        official,report['direct_ic_ground_lead_emission']=suppress_direct_ic_ground_leads(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='direct_ic_ground_lead_emission_audit',detail=report['direct_ic_ground_lead_emission']))
    owned_node_endpoints=(config.get('output_refinement',{}) or {}).get('owned_node_wire_endpoints',False)
    if type(owned_node_endpoints) is not bool:
        raise ValueError('Owned-node wire endpoints require boolean mode')
    if owned_node_endpoints:
        from .owned_node_wire_endpoints import restore_owned_node_wire_endpoints
        official,report['owned_node_wire_endpoints']=restore_owned_node_wire_endpoints(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['warnings'].append(dict(type='owned_node_wire_endpoint_audit',detail=report['owned_node_wire_endpoints']))
    passive_terminal_bends=(config.get('output_refinement',{}) or {}).get('passive_terminal_bend_wires',False)
    if type(passive_terminal_bends) is not bool:
        raise ValueError('Passive terminal bend wires require boolean mode')
    if passive_terminal_bends:
        from .passive_terminal_bend_wires import restore_passive_terminal_bends
        official,report['passive_terminal_bend_wires']=restore_passive_terminal_bends(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='passive_terminal_bend_wire_audit',detail=report['passive_terminal_bend_wires']))
    direct_resistor_power_stems=(config.get('output_refinement',{}) or {}).get('direct_resistor_power_stem_emission',False)
    if type(direct_resistor_power_stems) is not bool:
        raise ValueError('Direct resistor/power stem emission requires boolean mode')
    if direct_resistor_power_stems:
        from .direct_resistor_power_stem_emission import suppress_direct_resistor_power_stems
        official,report['direct_resistor_power_stem_emission']=suppress_direct_resistor_power_stems(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='direct_resistor_power_stem_audit',detail=report['direct_resistor_power_stem_emission']))
    model_reference_conflicts=(config.get('output_refinement',{}) or {}).get('model_reference_conflicts',False)
    if type(model_reference_conflicts) is not bool:
        raise ValueError('Model-reference conflict withdrawal requires boolean mode')
    if model_reference_conflicts:
        from .model_reference_conflicts import withdraw_model_reference_conflicts
        official,report['model_reference_conflicts']=withdraw_model_reference_conflicts(official,rgb,y_origin)
        report['counts'].update(components=len(official['components']),pins=sum(len(g) for g in official['pins'].values()),nets=len(official['nets']))
        report['warnings'].append(dict(type='model_reference_conflict_audit',detail=report['model_reference_conflicts']))
    ground_terminal_recovery=(config.get('output_refinement',{}) or {}).get('model_ground_terminal_recovery',False)
    if type(ground_terminal_recovery) is not bool:
        raise ValueError('Model-ground terminal recovery requires boolean mode')
    if ground_terminal_recovery and not model_reference_conflicts:
        raise ValueError('Ground-terminal recovery requires source model-reference conflict review')
    if ground_terminal_recovery:
        from .model_ground_terminal_recovery import recover_model_ground_terminals
        official,report['model_ground_terminal_recovery']=recover_model_ground_terminals(
            official,rgb,y_origin,getattr(ocr,'recognize_symbol_views',None),
            targets=report['model_reference_conflicts']['withdrawn'],junctions=perception['junctions'])
        for p in report['model_ground_terminal_recovery']['added']:
            report['pin_attachments'][p['host']+'.'+p['labels']['number']]='source_numbered_ground_contact'
            report['pin_attachments'][p['ground_component']+'.1']='source_shared_ground_contact'
        report['counts'].update(components=len(official['components']),pins=sum(len(g) for g in official['pins'].values()),nets=len(official['nets']))
        report['warnings'].append(dict(type='model_ground_terminal_audit',detail=report['model_ground_terminal_recovery']))
    junction_rail_bridges=(config.get('output_refinement',{}) or {}).get('junction_rail_bridges',False)
    if type(junction_rail_bridges) is not bool:
        raise ValueError('Junction rail bridges require boolean mode')
    if junction_rail_bridges:
        from .junction_rail_bridges import restore_junction_rail_bridges
        official,report['junction_rail_bridges']=restore_junction_rail_bridges(
            official,rgb,y_origin,junctions=perception['junctions'])
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='junction_rail_bridge_audit',detail=report['junction_rail_bridges']))
    if measured_gray_ports and gray_port_observation is not None:
        from .gray_port_output import apply_measured_gray_ports
        official,report['measured_gray_ports']=apply_measured_gray_ports(
            official,gray_port_rows,gray_port_observation,rgb,perception,ocr,topo_settings,y_origin)
        report['counts'].update(components=len(official['components']),
            pins=sum(len(g) for g in official['pins'].values()),nets=len(official['nets']))
        report['emitted_edge_count']=sum(len(n['edges']) for n in official['nets'].values())
        report['warnings'].append(dict(type='measured_gray_port_final_audit',detail=report['measured_gray_ports']))
    if marked_power_singletons:
        from .terminal_marker_review import prune_marked_power_singletons
        official, report['marked_power_singletons'] = prune_marked_power_singletons(
            official, rgb, y_origin)
        report['counts']['nets'] = len(official['nets'])
        report['warnings'].append(dict(type='marked_power_singleton_audit',
                                       detail=report['marked_power_singletons']))
    if observed_numbers:
        from .observed_pin_number_review import review_observed_numbers
        official,report['observed_pin_number_review']=review_observed_numbers(
            official,rgb,y_origin,getattr(ocr,'recognize_symbol_views',None))
        for change in report['observed_pin_number_review']['changes']:
            report['pin_attachments'].pop(change['component']+'.'+change['old'],None)
            report['pin_attachments'][change['component']+'.'+change['number']]='observed_intact_number_and_name'
        report['warnings'].append(dict(type='observed_pin_number_audit',detail=report['observed_pin_number_review']))
    if measured_terminal_ids:
        from .measured_terminal_identity import review_measured_terminal_ids
        official,report['measured_terminal_identity']=review_measured_terminal_ids(
            official,rgb,y_origin,getattr(ocr,'recognize_symbol_views',None),allow_name_updates=measured_terminal_names)
        for change in report['measured_terminal_identity']['changes']:
            report['pin_attachments'].pop(change['component']+'.'+change['old'],None)
            report['pin_attachments'][change['component']+'.'+change['number']]='measured_whole_terminal_words'
        report['warnings'].append(dict(type='measured_terminal_identity_audit',detail=report['measured_terminal_identity']))
    if physical_units:
        from .physical_unit_identity import reconcile_units
        official, report['physical_unit_identity'] = reconcile_units(official)
        identity_map = report['physical_unit_identity']['identity_map']
        report['pin_attachments'] = {
            identity_map.get(key.rsplit('.', 1)[0], key.rsplit('.', 1)[0])+'.'+key.rsplit('.', 1)[1]: value
            for key, value in report['pin_attachments'].items()}
        report['counts'].update(components=len(official['components']),
            pins=sum(len(group) for group in official['pins'].values()))
        report['warnings'].append(dict(type='physical_unit_identity_audit',
            detail=report['physical_unit_identity']))
    if source_short_paths:
        from .short_terminal_paths import restore_short_terminal_paths
        official,report['source_terminal_short_paths']=restore_short_terminal_paths(
            official,rgb,y_origin,circular_review,texts=texts)
        for change in report['source_terminal_short_paths']['added']:
            for ref in change['members']:
                report['pin_attachments'][ref]='verified_short_green_pixel_path'
        report['counts']['nets']=len(official['nets'])
        report['warnings'].append(dict(type='source_terminal_short_paths_audit',detail=report['source_terminal_short_paths']))
    if model_only_frames:
        from .frame_body_inventory import observe_frame_bodies
        from .source_frame_identity import observe_frame_identities,append_model_only_output
        model_frame_review=observe_frame_identities(rgb,observe_frame_bodies(rgb),texts,
            getattr(ocr,'recognize_symbol_views',None),getattr(detector,'pin_library',{}).keys())
        official,model_frame_merge=append_model_only_output(official,model_frame_review,rgb,y_origin)
        report['counts']['components']=len(official['components'])
        report['warnings'].append(dict(type='source_model_only_frame_audit',views=model_frame_review['views'],
            model_only_hypotheses=len(model_frame_review['model_only_bodies']),**model_frame_merge))
    if indexed_pin_names:
        from .indexed_pin_name_semantics import apply_index_name_semantics
        official,report['indexed_pin_name_semantics']=apply_index_name_semantics(official)
        report['warnings'].append(dict(type='indexed_pin_name_semantics_audit',
            detail=report['indexed_pin_name_semantics']))
    if (config.get("output_refinement") or {}).get("source_ground_bodies") is True:
        from .source_ground_bodies import append_source_ground_bodies

        report["source_ground_bodies"] = append_source_ground_bodies(official, rgb, y_origin)
        report["counts"]["components"] = len(official["components"])
    if source_resistor_bodies:
        from .source_resistor_bodies import append_source_resistor_bodies

        report["source_resistor_bodies"] = append_source_resistor_bodies(
            official, rgb, y_origin, source_resistor_texts, getattr(ocr, "recognize_symbol_views", None))
        report["counts"]["components"] = len(official["components"])
    isolated_ground_tips = (config.get("output_refinement") or {}).get("isolated_ground_tips", False)
    require(type(isolated_ground_tips) is bool, "Isolated ground tips require boolean opt-in")
    weak_ground_chroma = (config.get("output_refinement") or {}).get("weak_ground_chroma", False)
    require(type(weak_ground_chroma) is bool and (not weak_ground_chroma or isolated_ground_tips),
            "Weak ground chroma requires isolated ground tips")
    if isolated_ground_tips:
        from .measured_ground_contacts import refine_measured_ground_contacts

        official, report["isolated_ground_tips"] = refine_measured_ground_contacts(
            official, rgb, y_origin, junctions=perception["junctions"], max_changes=32,
            isolated_only=True, weak_chroma_fallback=weak_ground_chroma)
    horizontal_arrow_power = (config.get("output_refinement") or {}).get("horizontal_arrow_power", False)
    box_origin = height if topo_settings.get("box_y_mode", "continuous") == "continuous" else height - 1
    require(type(horizontal_arrow_power) is bool, "Horizontal arrow power requires boolean opt-in")
    reader = getattr(ocr, "recognize_symbol_views", None)
    if horizontal_arrow_power and callable(reader):
        from .horizontal_arrow_power import recover_horizontal_arrow_power

        official, changes = recover_horizontal_arrow_power(
            official, rgb, y_origin, reader, junctions=perception["junctions"], box_origin=box_origin)
        report["horizontal_arrow_power"] = changes
        report["counts"]["components"] = len(official["components"])
        report["counts"]["pins"] = sum(len(group) for group in official["pins"].values())
        for change in changes:
            report["pin_attachments"][change["component"] + ".1"] = "observed_horizontal_arrow"
    horizontal_arrow_plus = (config.get("output_refinement") or {}).get("horizontal_arrow_plus", False)
    require(type(horizontal_arrow_plus) is bool, "Horizontal arrow plus recovery requires boolean opt-in")
    if horizontal_arrow_plus and callable(reader):
        from .horizontal_arrow_power import restore_horizontal_arrow_plus

        official, report["horizontal_arrow_plus"] = restore_horizontal_arrow_plus(
            official, rgb, y_origin, reader, box_origin=box_origin)
    missing_box_terminals = (config.get("output_refinement") or {}).get("missing_box_wire_terminals", False)
    require(type(missing_box_terminals) is bool, "Missing box wire terminals require boolean opt-in")
    if missing_box_terminals and callable(reader):
        from .missing_box_wire_terminals import recover_missing_box_wire_terminals

        official, changes = recover_missing_box_wire_terminals(
            official, rgb, y_origin, reader, box_origin=box_origin)
        report["missing_box_wire_terminals"] = changes
        report["counts"]["pins"] = sum(len(group) for group in official["pins"].values())
        for change in changes:
            terminal = change["component"] + "." + change["number"]
            report["pin_attachments"][terminal] = "observed_box_wire_endpoint"
    one_sided_connectors = (config.get("output_refinement") or {}).get("one_sided_connectors", False)
    require(type(one_sided_connectors) is bool, "One-sided connector recovery requires boolean opt-in")
    connector_number_fallback = (config.get("output_refinement") or {}).get(
        "one_sided_connector_number_fallback", False)
    require(type(connector_number_fallback) is bool and (not connector_number_fallback or one_sided_connectors),
            "Connector number fallback requires one-sided connector recovery")
    if one_sided_connectors and callable(reader) and callable(getattr(ocr, "_read", None)):
        from .one_sided_connector_attachment import append_one_sided_connectors
        from .one_sided_connector_observation import observe_one_sided_connectors

        proposals = observe_one_sided_connectors(rgb, ocr, number_strip_fallback=connector_number_fallback)
        official, changes = append_one_sided_connectors(
            official, rgb, y_origin, proposals, box_origin=box_origin)
        report["one_sided_connectors"] = changes
        report["counts"]["components"] = len(official["components"])
        report["counts"]["pins"] = sum(len(group) for group in official["pins"].values())
        for change in changes:
            for number in change["attachments"]:
                report["pin_attachments"][change["component"] + "." + number] = "observed_connector_wire"
    resistor_boundaries = (config.get("output_refinement") or {}).get("resistor_axial_boundaries", False)
    require(type(resistor_boundaries) is bool, "Resistor axial boundaries require boolean opt-in")
    resistor_ground_leads = (config.get("output_refinement") or {}).get("resistor_ground_leads", False)
    require(type(resistor_ground_leads) is bool and (not resistor_ground_leads or resistor_boundaries),
            "Resistor ground leads require resistor axial boundaries")
    if resistor_boundaries:
        from .resistor_axial_boundary import (observe_resistor_axial_boundaries,
                                              recover_resistor_ground_leads,
                                              refine_resistor_axial_boundaries)

        observations = observe_resistor_axial_boundaries(official, rgb, y_origin, box_origin=box_origin)
        official, report["resistor_axial_boundaries"] = refine_resistor_axial_boundaries(
            official, rgb, y_origin, box_origin=box_origin, observations=observations)
        if resistor_ground_leads:
            official, changes = recover_resistor_ground_leads(official, rgb, y_origin, observations)
            report["resistor_ground_leads"] = changes
            report["counts"]["nets"] = len(official["nets"])
            for change in changes:
                report["pin_attachments"][change["terminal"]] = "observed_resistor_ground_wire"
    slender_headers = (config.get("output_refinement") or {}).get("slender_headers", False)
    require(type(slender_headers) is bool, "Slender headers require boolean opt-in")
    side_header_captions = (config.get("output_refinement") or {}).get("slender_header_side_captions", False)
    require(type(side_header_captions) is bool and (not side_header_captions or slender_headers),
            "Side header captions require slender header recovery")
    header_digit_retry = (config.get("output_refinement") or {}).get("slender_header_digit_retry", False)
    require(type(header_digit_retry) is bool and (not header_digit_retry or slender_headers),
            "Header digit retry requires slender header recovery")
    header_signal_labels = (config.get("output_refinement") or {}).get("slender_header_signal_labels", False)
    require(type(header_signal_labels) is bool and (not header_signal_labels or slender_headers),
            "Header signal labels require slender header recovery")
    if slender_headers and callable(reader) and callable(getattr(ocr, "_read", None)):
        from .slender_header_attachment import append_slender_headers
        from .slender_header_observation import observe_slender_headers
        from .slender_header_wire_trace import trace_slender_header_wires

        headers = observe_slender_headers(
            rgb, ocr, side_captions=side_header_captions, digit_retry=header_digit_retry)
        traces = trace_slender_header_wires(rgb, headers) if headers else []
        official, changes = append_slender_headers(
            official, headers, traces, y_origin, box_origin=box_origin)
        report["slender_headers"] = changes
        report["counts"]["components"] = len(official["components"])
        report["counts"]["pins"] = sum(len(group) for group in official["pins"].values())
        for change in changes:
            for number in change["attachments"]:
                report["pin_attachments"][change["component"] + "." + number] = "observed_header_power_wire"
        if header_signal_labels and changes:
            from .slender_header_signal_ownership import append_header_signal_leads, read_header_signal_candidates

            page_words = [word for word in texts if "source" not in word]
            added_headers = {change["component"] for change in changes}
            signal_traces = [trace for trace in traces if trace["component"] in added_headers]
            candidates = read_header_signal_candidates(rgb, headers, signal_traces, page_words, ocr._read)
            official, signal_changes = append_header_signal_leads(
                official, rgb, signal_traces, candidates, page_words, y_origin,
                recognize=reader)
            report["slender_header_signal_labels"] = signal_changes
            report["counts"]["nets"] = len(official["nets"])
            for change in signal_changes:
                terminal = change["component"] + "." + change["pin"]
                report["pin_attachments"][terminal] = "observed_header_signal_wire"
        if horizontal_arrow_power and changes:
            from .horizontal_arrow_power import recover_header_arrow_power

            official, arrow_changes = recover_header_arrow_power(
                official, rgb, y_origin, traces, reader, box_origin=box_origin)
            report["header_arrow_power"] = arrow_changes
            report["counts"].update(
                components=len(official["components"]), nets=len(official["nets"]),
                pins=sum(len(group) for group in official["pins"].values()))
            for change in arrow_changes:
                report["pin_attachments"][change["terminal"]] = "observed_header_power_wire"
        if literal_ground_review and changes:
            from .header_ground_recovery import recover_header_grounds

            ground_contacts = [
                {"contact": row["point"], "outward": row["outward"]}
                for kind in ("added", "refined") for row in literal_ground_review.get(kind, [])
            ]
            added_headers = {change["component"] for change in changes}
            official, ground_changes = recover_header_grounds(
                official, rgb, y_origin,
                [header for header in headers if header["designator"] in added_headers],
                ground_contacts)
            report["header_ground_recovery"] = ground_changes
            report["counts"]["nets"] = len(official["nets"])
    duplicate_voltage_arrows = (config.get("output_refinement") or {}).get("duplicate_voltage_arrows", False)
    require(type(duplicate_voltage_arrows) is bool, "Duplicate voltage arrow review requires boolean opt-in")
    if duplicate_voltage_arrows and callable(reader):
        from .duplicate_voltage_arrow import remove_duplicate_voltage_arrows

        official, changes = remove_duplicate_voltage_arrows(
            official, rgb, y_origin, reader, box_origin=box_origin)
        report["duplicate_voltage_arrows"] = changes
        if changes:
            report["counts"]["components"] = len(official["components"])
            report["counts"]["pins"] = sum(len(group) for group in official["pins"].values())
            for change in changes:
                report["pin_attachments"].pop(change["removed"] + ".1", None)
    if junction_branches:
        from .junction_branch_geometry import split_filled_green_junctions
        official, changes = split_filled_green_junctions(official, rgb, y_origin)
        report['filled_green_junction_splits'] = changes
        report['emitted_edge_count'] = sum(len(net['edges']) for net in official['nets'].values())
    if (config.get("output_refinement", {}) or {}).get("green_wire_supplement", False):
        from .green_wire_supplement import recover_same_net_green_gaps
        official, additions = recover_same_net_green_gaps(official, rgb, y_origin)
        report['same_net_green_gaps'] = additions
        report['emitted_edge_count'] = sum(len(net['edges']) for net in official['nets'].values())
    return official, perception, report


def write_output(directory, case_id, payload, layout="flat"):
    directory = Path(directory)
    if layout == "flat":
        target = directory / f"{case_id}.json"
    else:
        require(layout == "nested", f"未知 layout: {layout}")
        target = directory / case_id / f"{case_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(data, encoding="utf-8", newline="\n")
    temporary.replace(target)
    return target


def summarize(reports):
    """Aggregate per-case warnings without pretending these are accuracy scores."""
    counter = {}
    for report in reports.values():
        for warning in report["warnings"]:
            counter[warning["type"]] = counter.get(warning["type"], 0) + 1
    attachments = {}
    for report in reports.values():
        for state in report["pin_attachments"].values():
            attachments[state] = attachments.get(state, 0) + 1
    return {
        "cases": len(reports),
        "warning_counts": dict(sorted(counter.items())),
        "pin_attachment_counts": dict(sorted(attachments.items())),
        "note": "计数用于定位故障来源，不是准确率，也不是官方评分",
    }


def finite_or_none(value):
    return value if finite(value) else None


def polygon_area(box):
    return max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))


def distance(a, b):
    return math.dist(a, b)


__all__ = ["CONFIG_SCHEMA", "load_config", "build_detector", "run_case", "write_output",
           "summarize", "draw_overlay", "polygon_area", "distance"]
