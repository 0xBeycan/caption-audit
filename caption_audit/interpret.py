"""What a finding means, and the question only the images can answer."""

from .constants import SEV_CRITICAL, SEV_WARNING

INTERP_HEADER = (
    "Every finding below has two possible causes and they need OPPOSITE fixes. "
    "This tool reads captions only. It cannot see the images, so it cannot tell "
    "which cause applies. It will not guess."
)

INTERP_A = (
    "(a) CAPTION HYGIENE - the concept actually varies across the images, but "
    "every caption mentions it anyway. The variation exists in pixels and is "
    "invisible to the loss because the text never distinguishes it. "
    "Fix: delete the word from the captions where it is not the point."
)

INTERP_B = (
    "(b) DATASET COMPOSITION - the concept is genuinely present in every image. "
    "Deleting the word changes nothing; the model still learns it from pixels, "
    "it just loses the handle you would have used to name it. "
    "Fix: shoot or collect contrast data."
)

INTERP_INTENDED = (
    "These terms were declared with --fuse: you have decided on purpose that "
    "they belong to the trigger rather than being separately promptable. They "
    "are excluded from the flag list and from the exit code. That is a valid "
    "choice for identity attributes, but it is still a choice - once trained, "
    "you will not be able to prompt these away or vary them at inference."
)

def interpretation_for(row):
    term = row["term"]
    n_docs = row["df"]
    q = ("Is '%s' actually visually present in all %d of those images? "
         "If yes -> dataset problem (b). If no -> caption problem (a)."
         % (term, n_docs))
    notes = []
    if row["p_given_trigger"] >= 0.999:
        notes.append("P(term | trigger) = 1.00 - this term never appears "
                     "independently of the trigger. The model has zero signal "
                     "to separate the two. This is the most dangerous class.")
    elif row["p_given_trigger"] >= 0.9:
        notes.append("P(term | trigger) = %.2f - nearly always co-present with "
                     "the trigger; separation signal is very thin."
                     % row["p_given_trigger"])
    if row["severity"] == SEV_CRITICAL:
        notes.append("At %.0f%% document frequency this is fused with the "
                     "trigger and will be unpromptable at inference."
                     % (100 * row["df_ratio"]))
    elif row["severity"] == SEV_WARNING:
        notes.append("At %.0f%% document frequency this is a strong bias and "
                     "will bleed into unrelated prompts."
                     % (100 * row["df_ratio"]))
    if row["n"] >= 2 or row["view"] == "segment":
        notes.append("This is a phrase, not an isolated word. A phrase locked "
                     "at this rate is a stronger signal than any of its "
                     "individual words.")
    return {"question": q, "notes": notes}
