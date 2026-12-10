"""Source holdouts and controlled removal of optional feature families."""

from .splits import check_splits, group_folds

SCENARIOS = {
    "clean": (),
    "without_links": ("url_",),
    "without_sender": ("snd_",),
    "without_links_or_sender": ("url_", "snd_"),
}


def remove_markers(frame, missing):
    modified = frame.copy()
    for prefix in missing:
        modified.loc[:, modified.columns.str.startswith(prefix)] = 0
    if "url_" in missing:
        modified["has_links"] = False
    if "snd_" in missing:
        modified["has_sender"] = False
        modified["snd_missing"] = 1
    return modified


def source_holdouts(frame):
    for source in sorted(frame["src"].unique()):
        held_out = frame.loc[frame["src"].eq(source)]
        other = frame.loc[frame["src"].ne(source)]
        eligible = other.loc[~other["group"].isin(held_out["group"])]
        validation = next(group_folds(eligible, 5))
        train = eligible.drop(validation.index)
        check_splits(train, validation, held_out)
        yield source, train, validation, held_out, len(other) - len(eligible)
