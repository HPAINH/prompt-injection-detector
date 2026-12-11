from pig.models.rules import RuleDetector
from pig.pipeline import calibrate, evaluate_all


def test_evaluate_all_resumes_from_cache(cfg, splits):
    det = RuleDetector()
    calibrate(det, splits["val"], 0.02)
    first = evaluate_all(cfg, {det.name: det}, splits, latency_n=5, val=splits["val"])
    cache = cfg.path("reports") / "_eval_cache" / f"{det.name}.pkl"
    assert cache.exists()

    class Broken(RuleDetector):
        def predict_proba(self, texts):
            raise AssertionError("must not be called when cached")

    second = evaluate_all(cfg, {det.name: Broken()}, splits, latency_n=5, val=splits["val"])
    assert second["test"][0]["f1"] == first["test"][0]["f1"]
