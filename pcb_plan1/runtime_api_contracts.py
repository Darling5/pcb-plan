"""Fail before image work when enabled stages and frozen dependencies disagree."""
import importlib
import inspect


def validate_enabled_runtime_apis(config):
    model=config.get('model_recovery',{}) or {}
    pins=config.get('pin_recovery',{}) or {}
    detector=(config.get('detector',{}) or {}).get('settings',{}) or {}
    required=[]
    if pins.get('aligned_numbered_connectors') is True:
        required.append(('aligned_terminal_banks','recover_aligned_numbered_connectors',([],None,None),
                         dict(pin_name_policy=pins.get('aligned_connector_pin_name_policy'),max_contacts=256)))
    if model.get('indexed_pin_name_semantics') is True:
        required.append(('indexed_pin_name_semantics','apply_index_name_semantics',({},),dict(max_changes=64)))
    if pins.get('measured_testpoint_ownership') is True:
        required.append(('measured_testpoint_ownership','merge_measured_testpoints',([],None,[]),{}))
    if pins.get('source_model_only_frames') is True:
        required.extend([
            ('source_frame_identity','observe_frame_identities',(None,{},[],None,()),dict(max_words=128)),
            ('source_frame_identity','append_model_only_output',({}, {},None,0),{})])
    if (config.get('wires',{}) or {}).get('source_terminal_short_paths') is True:
        required.extend([
            ('short_terminal_paths','restore_short_terminal_paths',({},None,0,{}),dict(texts=[])),
            ('pixel_branch_networks','propose_pixel_networks',(None,[]),dict(measured_filled_junctions=True))])
    if detector.get('source_circular_devices') is True:
        required.extend([
            ('source_circular_devices','recover_source_circular_devices',([],None,[],None,{},{}),{}),
            ('enclosure_caption_categories','classify_enclosure_captions',(None,{},[],None,{}),dict(semantic_model_context=True)),
            ('symbol_caption_ownership','bind_symbol_captions',([],[]),dict(known_models=()))])
    if model.get('measured_terminal_identity') is True:
        required.extend([
            ('pin_number_identity','apply_number_changes',({},[]),dict(allow_source_labels=True,allow_target_labels=True)),
            ('measured_terminal_identity','review_measured_terminal_ids',({},None,0,None),dict(allow_name_updates=False))])
    if model.get('connector_caption_roles') is True:
        required.append(('joint_caption_roles','recover_caption_roles',([],None,[],None),dict(known=(),connector_captions=True)))
    if pins.get('measured_terminal_banks') is True:
        required.append(('terminal_bank_recovery','recover_terminal_banks',([],None,None,{}),dict(joint_constraints=False)))
    if detector.get('contextual_zero_ohm_values') is True:
        options={'measured_body_ownership':True} if detector.get('contextual_zero_ohm_measured_body_ownership') is True else {}
        required.append(('contextual_zero_ohm','recover_contextual_zero_ohm',([],None,[],None),options))
    report=[]
    for name,function,args,kwargs in required:
        module=importlib.import_module('.'+name,__package__)
        target=getattr(module,function)
        signature=inspect.signature(target)
        try:signature.bind(*args,**kwargs)
        except TypeError as error:
            raise RuntimeError('Enabled stage requires incompatible runtime API: '+name+'.'+function+str(signature)) from error
        report.append(dict(module=name,function=function,signature=str(signature)))
    return report
