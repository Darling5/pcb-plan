"""Per-case optional Qwen name review and truthful runner token accounting."""
import os

from .qwen_conflict_review import review_pin_name


class PinNameReviewer:
    def __init__(self, *, budget_path=None, allow_live=False, transport=None):
        self.budget_path = budget_path
        self.allow_live = allow_live
        self.transport = transport
        self.results = []

    def __call__(self, evidence):
        if self.allow_live and not self.budget_path:
            result = dict(decision='abstain',reason='persistent_budget_path_missing',api_calls=0)
        else:
            result = review_pin_name(evidence,budget_path=self.budget_path or 'unused',
                allow_live=self.allow_live,transport=self.transport)
        self.results.append(result)
        return result

    def usage(self):
        calls = sum(r.get('api_calls',0) for r in self.results)
        live = [r for r in self.results if r.get('api_calls',0)]
        keys = ('total_tokens','prompt_tokens','completion_tokens')
        complete = all(r.get('usage_complete') is True and all(
            type(r.get(k)) is int and r[k] >= 0 for k in keys)
            and r['total_tokens']==r['prompt_tokens']+r['completion_tokens'] for r in live)
        return dict(api_calls=calls,usage_complete=complete,
                    **{k:sum(r[k] for r in live) if complete else None for k in keys})


def make_pin_name_reviewer():
    # Explicit process environment only; credentials never enter config/artifacts.
    return PinNameReviewer(budget_path=os.environ.get('PCB_QWEN_BUDGET_PATH'),
                           allow_live=os.environ.get('PCB_QWEN_ALLOW_LIVE')=='1')
