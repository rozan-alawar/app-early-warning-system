"""
config.py - Project settings and constants (used by the other files).
"""

# Words that usually mean a serious technical problem (English + Arabic)
CRITICAL_WORDS = [
    "crash", "crashes", "bug", "error", "freeze", "stuck", "slow", "not working",
    "doesn't work", "fail", "failed", "login", "payment", "refund", "money",
    "scam", "otp", "update", "loading", "lag", "cancel", "charged", "worst",
    "لا يعمل", "مشكلة", "خطأ", "تعليق", "بطيء", "علق", "فلوس", "استرجاع", "تحديث", "سيء",
]

# The numeric features the models will learn from
FEATURE_COLUMNS = [
    "comment_length",
    "exclamation_count",
    "thumbs_up",
    "critical_words_count",
    "hour",
]
