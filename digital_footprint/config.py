"""Configuration constants for the Over-Sharing Risk Scorer (milestone 1)."""

# Sensitivity weights from the base paper, Table 2.
SENSITIVITY_WEIGHTS = {
    "contact": 0.6,
    "email": 0.183,
    "phone": 0.6,
    "address": 0.85,
    "gpe_loc": 0.4,
    "person": 0.3,
    "relationship": 0.5,
    "religious": 0.75,
    "political": 0.75,
    "workplace": 0.45,
}

# Keyword lists for simple caption classifiers (case-insensitive phrase matching).
KEYWORD_LISTS = {
    "relationship": [
        "married",
        "single",
        "engaged",
        "in a relationship",
        "girlfriend",
        "boyfriend",
        "fiancé",
        "fiancee",
        "husband",
        "wife",
        "dating",
        "it's complicated",
        "divorced",
    ],
    "religious": [
        "christian",
        "catholic",
        "muslim",
        "islam",
        "hindu",
        "buddhist",
        "sikh",
        "jewish",
        "atheist",
        "agnostic",
        "church",
        "temple",
        "mosque",
        "gurudwara",
        "bible verse",
        "quran",
    ],
    "political": [
        "democrat",
        "republican",
        "conservative",
        "liberal",
        "left-wing",
        "right-wing",
        "bjp",
        "congress party",
        "communist",
        "socialist",
        "election campaign",
        "voted for",
    ],
    "workplace": [
        "works at",
        "working at",
        "employed at",
        "joined as",
        "intern at",
        "proud to work at",
        "excited to join",
        "my team at",
        "colleagues at",
    ],
}

# Privacy scoping: ONLY these paths (relative to --export-dir) may be read.
# DMs (messages/) and personal_information/inbox/ are deliberately excluded
# because they were never publicly over-shared and fall outside this model.
WHITELISTED_EXPORT_FILES = (
    "your_instagram_activity/media/other_content.html",
    "your_instagram_activity/media/profile_photos.html",
    "your_instagram_activity/media/stories.html",
    "your_instagram_activity/comments/post_comments_1.html",
    "personal_information/personal_information/personal_information.html",
    "personal_information/personal_information/instagram_profile_information.html",
)

# HTML sources parsed into normalized post records for milestone 1.
POST_SOURCE_PATHS = (
    "your_instagram_activity/media/other_content.html",
    "your_instagram_activity/media/profile_photos.html",
    "your_instagram_activity/media/stories.html",
    "your_instagram_activity/comments/post_comments_1.html",
)

# Visibility sub-score tuning (milestone 1 defaults).
ACCESSIBILITY_PUBLIC = 5
ACCESSIBILITY_PRIVATE = 2
DIFFICULTY_CAPTION_TEXT = 1.0
VISIBILITY_BLEND_WEIGHTS = {
    "accessibility": 0.4,
    "difficulty": 0.2,
    "reliability": 0.4,
}
