
"""Central experiment configuration."""

# ---------------- corpus ----------------
CULTURES = ["EnglishUS", "EnglishIndia", "SpanishMexico", "Romanian"]
CULTURES_ENGLISH = ["EnglishUS", "EnglishIndia"]

TOPICS = {
    "ab": "abortion",
    "bf": "bestFriend",
    "dp": "deathPenalty"}

TOPIC_NAMES = ["Abortion", "Best Friend", "Death Penalty"]

LABELS = {
    "True": "truthful",
    "False": "deceptive"}

LABEL2ID = {"truthful": 0, "deceptive": 1}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}
POSITIVE_ID = LABEL2ID["deceptive"]       # class whose probability is saved and scored

# ---------------- experiment design ----------------
SEEDS = [0, 1, 2]                         # for methods whose training is random
DETERMINISTIC_METHODS = ["length_only", "tfidf_lr", "frozen_lr"]   # one run, the seed makes no difference

EVAL_SETS = ["test_topic", "test_other_culture_same_topic", "test_other_culture_full"]
POOLED_EVAL_SETS = ["test_topic", "test_other_culture_same_topic"]  # pooled over the three held-out topics
FULL_EVAL_SET = "test_other_culture_full"                           # reported per held-out run
EVAL_SET_LABELS = {
    "test_topic": "New topic, same population",
    "test_other_culture_same_topic": "New topic + new population",
    "test_other_culture_full": "New population, all topics"}

# ---------------- full fine-tuning ----------------
BERT_NAME = "answerdotai/ModernBERT-base"
MAX_LENGTH = 512
RANDOM_SEED = 42
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
EPOCHS = 3
WEIGHT_DECAY = 0.01
METRIC_FOR_BEST_MODEL = "f1_macro"

# ---------------- frozen embeddings, SetFit, baselines ----------------
EMBED_MODEL = "Alibaba-NLP/gte-modernbert-base"   # verify the name on the Hub
EMBED_MAX_SEQ_LEN = 512
ENCODE_BATCH_SIZE = 16
SETFIT_ARGS = dict(batch_size=16, num_epochs=1, num_iterations=20, body_learning_rate=5e-6)
LR_MAX_ITER = 2000                        # logistic regression (frozen embeddings, TF-IDF)
TFIDF_MIN_DF = 3                          # TF-IDF drops words in fewer than this many statements

# ---------------- evaluation ----------------
METRIC = "auroc"                          # metric shown in the plots: "auroc" or "acc" (accuracy at the 0.5 cutoff)
METRIC_NAMES = {"auroc": "AUROC", "acc": "Accuracy"}                                  # axis labels
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 0
DECISION_THRESHOLD = 0.5                  # cutoff for accuracy

# ---------------- method display (plots and tables) ----------------
METHOD_ORDER = ["length_only", "tfidf_lr", "frozen_lr", "setfit", "finetune"]
METHOD_NAMES = {"length_only": "Length only", "tfidf_lr": "TF-IDF + LR", "frozen_lr": "Frozen + LR",
                "setfit": "SetFit", "finetune": "Fine-tuned"}
METHOD_COLORS = {"length_only": "#7F7F7F", "tfidf_lr": "#CC79A7", "frozen_lr": "#0072B2",
                 "setfit": "#D55E00", "finetune": "#009E73"}       # colour-blind safe
BASELINE_METHODS = ["length_only", "tfidf_lr"]                     # drawn as squares
REFERENCE_METHOD = "length_only"                                   # drawn as a grey band in the dot plot
ADAPTATION_REFERENCE = "frozen_lr"                                 # the summary table compares methods with this one too
