"""Optional bounded O/0 disambiguation for numbered peripheral identifiers."""
import itertools
import re


# These are peripheral families, not complete net names or board-specific answers.
FAMILIES = ('GPIO', 'UART', 'USART', 'SPI', 'I2C', 'I2S', 'ADC', 'DAC',
            'TIM', 'PWM', 'CAN', 'USB', 'SDIO')
NUMBERED = re.compile(r'(?:'+'|'.join(FAMILIES)+r')[0-9]{1,3}')


def resolve_identifier(label):
    """Only uniquely parsed numbered chunks change; unknown chunks stay literal."""
    chunks = label.split('_')
    changes = []
    for index, chunk in enumerate(chunks):
        if NUMBERED.fullmatch(chunk):
            continue
        positions = [i for i, ch in enumerate(chunk) if ch in 'O0']
        if not positions or len(positions) > 4:
            continue
        valid = set()
        for choices in itertools.product('O0', repeat=len(positions)):
            chars = list(chunk)
            for position, ch in zip(positions, choices):
                chars[position] = ch
            candidate = ''.join(chars)
            if NUMBERED.fullmatch(candidate):
                valid.add(candidate)
        if len(valid) == 1:
            candidate = valid.pop()
            changes.append(dict(chunk=index, before=chunk, after=candidate,
                                reason='unique_numbered_peripheral_parse'))
            chunks[index] = candidate
    return '_'.join(chunks), changes
