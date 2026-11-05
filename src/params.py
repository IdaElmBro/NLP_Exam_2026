"""Central experiment configuration."""


# corpus configuration
CULTURES = ["EnglishUS", "EnglishIndia", "SpanishMexico", "Romanian"]
CULTURES_ENGLISH = ["EnglishUS", "EnglishIndia"]


TOPICS = {
    "ab": "abortion",
    "bf": "bestFriend",
    "dp": "deathPenalty"
}

TOPIC_NAMES = [
    "Abortion",
    "Best Friend",
    "Death Penalty"
]

LABELS = {
    "True": "truthful",
    "False": "deceptive"
}

LABEL2ID = {"truthful": 0, "deceptive": 1}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}

# BERT model
BERT_NAME = "bert-base-uncased"
MAX_LENGTH = 256

# Data splitting
RANDOM_SEED = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

# Training
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
EPOCHS = 3
WEIGHT_DECAY = 0.01


# Evaluation

METRIC_FOR_BEST_MODEL = "f1"
REPORT_TO = "none"