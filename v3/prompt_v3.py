"""One fixed expression-only template, used for SFT, GRPO and greedy inference."""
from reward import parse_answer, INVALID

def messages(expression):
    return [{'role':'user','content': (
        'Solve the arithmetic expression using standard order of operations. '
        'Write short equations, doing parentheses first and multiplication before addition or subtraction. '
        'For multiplication use place-value partial products (tens and ones), then add them two at a time, writing each running sum. '
        'End with exactly one separate line FINAL: followed by the integer answer.\n'
        f'Expression: {expression}') }]
