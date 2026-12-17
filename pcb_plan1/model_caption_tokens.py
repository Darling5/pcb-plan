"""Lexical screening for library-independent model caption *candidates*.

This is not a device identity decision. A caller must still establish source
frame ownership, a separately confirmed reference and fresh complete-word
readings. No model table, coordinate or expected image identity is consumed.
"""
import re
from .segment import classify_designator,is_resistance_value
from .passive_values import is_capacitance_value
from .power import classify_power_label


_PIN=re.compile(r'(?:P[A-K][0-9]{1,3}|P[0-9]+\.[0-9]+|'
    r'(?:GPIO|ADC|DAC|UART|USART|SPI|I2C|I2S|SDIO|PWM|TIM|TIMER|CLK|RESET|VREF|'
    r'SCL|SDA|SDI|SDO|SDIN|SDOUT|MOSI|MISO|SCK|TCK|TDI|TDO|TMS|TXD|RXD|CTS|RTS)[0-9]*)')
_PACKAGE=re.compile(r'(?:DIP|PDIP|SOIC|SOP|SSOP|TSSOP|QFN|DFN|BGA|LQFP|TQFP|SOT)-?[0-9]+(?:-[0-9]+)?')
# The output-type classifier deliberately omits several connector/testpoint
# prefixes. Its vocabulary is therefore not a complete reference-role screen.
# Multipart references such as J15C remain reference-shaped, not chip models.
_REFERENCE_ROLE=re.compile(r'(?:J|JP|CN|CON|P|TP|SW)[0-9]{1,5}[A-Z]?')
_QUANTITY=re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*'
    r'(?:[NUMKMG]?HZ|[NUMKMG]?[VAFHWS]|OHM|KOHM|MOHM|%)',re.I)


def model_caption_candidate(token):
    """Return eligibility and rejection reason; never confirm a model."""
    if not isinstance(token,str):return dict(eligible=False,reason='not_literal_text')
    word=token.strip();key=word.upper()
    if not 4<=len(key)<=40 or not re.fullmatch(r'[A-Z0-9][A-Z0-9./+-]*',key):
        return dict(eligible=False,reason='not_one_model_shaped_word')
    if (is_resistance_value(word) or is_capacitance_value(word) or _QUANTITY.fullmatch(key)
        or classify_power_label(word) is not None):
        return dict(eligible=False,reason='value_or_power_label')
    if _PIN.fullmatch(key):return dict(eligible=False,reason='pin_or_signal_name')
    if _PACKAGE.fullmatch(key):return dict(eligible=False,reason='package_name')
    if classify_designator(word) is not None or _REFERENCE_ROLE.fullmatch(key):
        return dict(eligible=False,reason='reference_shaped_requires_independent_model_evidence')
    # Pure numeric labels and a merged leading pin number plus XIN/XOUT do
    # not become models. Numeric-leading transistor/memory models remain.
    if not re.search(r'[A-Z].*[0-9]',key):
        return dict(eligible=False,reason='no_letter_followed_by_model_digits')
    return dict(eligible=True,reason='lexical_candidate_only')
