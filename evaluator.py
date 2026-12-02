"""METEOR 评估核心模块（与 Web 框架无关，可单独测试或复用）。"""
import re
from statistics import mean

import nltk
from nltk.translate.meteor_score import meteor_score

SUPPORTED_LANGS = {
    "en": "英语（精确 + 词干 + WordNet 同义词匹配）",
    "zh": "中文（jieba 分词，仅精确匹配）",
    "other": "其他语言（按空格/标点切分，仅精确匹配）",
}

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def ensure_nltk_data() -> None:
    """确保 WordNet 数据已下载（首次启动需要联网）。"""
    for pkg in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


class _NoWordNet:
    """占位对象：让 NLTK 跳过同义词匹配阶段（用于中文等无 WordNet 资源的语言）。"""

    def synsets(self, *args, **kwargs):
        return []


class _IdentityStemmer:
    """占位词干器：不做词干还原。"""

    def stem(self, word):
        return word


def tokenize(text: str, lang: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if lang == "zh":
        import jieba  # 延迟导入，加快启动

        return [t for t in jieba.lcut(text) if t.strip()]
    return _TOKEN_RE.findall(text.lower())


def sentence_meteor(hypothesis: str, references: list[str], lang: str = "en") -> float:
    """计算单个句子的 METEOR 分数（多参考译文时取最高分）。"""
    hyp_tokens = tokenize(hypothesis, lang)
    ref_tokens = [tokenize(r, lang) for r in references if r and r.strip()]
    if not hyp_tokens or not ref_tokens:
        return 0.0

    if lang == "en":
        return float(meteor_score(ref_tokens, hyp_tokens))
    return float(
        meteor_score(
            ref_tokens,
            hyp_tokens,
            stemmer=_IdentityStemmer(),
            wordnet=_NoWordNet(),
        )
    )


def evaluate_batch(hypotheses: list[str], references: list[list[str]], lang: str = "en") -> dict:
    """批量评估。

    hypotheses: 机器译文列表
    references: 与 hypotheses 等长，每项是该句的参考译文列表
    返回逐句分数与平均分（语料级分数此处取句子分数的平均值）。
    """
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"不支持的语言选项：{lang}")
    if len(hypotheses) != len(references):
        raise ValueError(
            f"译文数量（{len(hypotheses)}）与参考译文数量（{len(references)}）不一致"
        )
    if not hypotheses:
        raise ValueError("没有可评估的数据")

    items = []
    for i, (hyp, refs) in enumerate(zip(hypotheses, references), start=1):
        score = sentence_meteor(hyp, refs, lang)
        items.append(
            {"index": i, "hypothesis": hyp, "references": refs, "score": round(score, 4)}
        )

    scores = [it["score"] for it in items]
    return {
        "lang": lang,
        "count": len(items),
        "average": round(mean(scores), 4),
        "min": min(scores),
        "max": max(scores),
        "items": items,
    }