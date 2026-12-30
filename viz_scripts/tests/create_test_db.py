# One-off: load each server real_examples dataset as a separate user and run the intake pipeline.
# Run via docker-compose.recreate-test-exp.yml, which also dumps the result and regenerates the expected values.
# Users are routed by their inputs: MULTILABEL inputs go to the stage-program DB, ENKETO (survey) inputs to the stage-timeuse DB.
# users with no inputs (base users) go to both DBs
import argparse
import json
import logging
import os
import types
from unittest import mock

import numpy as np

import emission.core.deployment_config as ecdc
import emission.core.get_database as edb
import emission.storage.json_wrappers as esj
import emission.tests.common as etc

DATA_DIR = "emission/tests/data/real_examples"
INPUT_SUFFIXES = [".user_inputs", ".mode_confirm", ".purpose_confirm"]
NON_DATA_MARKERS = [".ground_truth", ".expected_"] + INPUT_SUFFIXES
# ENKETO (survey) inputs; everything else in the inputs is MULTILABEL
SURVEY_INPUT_KEYS = {"manual/trip_user_input", "manual/trip_addition_input", "manual/place_addition_input"}
# Its base data needs an Overpass query that is not in the cached fixtures; excluded from both DBs
EXCLUDED = {"shankari_2023-04-14"}
# Loaded as one user, in order, as TestPipelineRealData.testZeroDurationPlaceInterpolationSingleSync does;
# 2016-01-13 alone needs an Overpass query that is not in the cached fixtures
SAME_USER_FILES = ["shankari_2016-01-12", "shankari_2016-01-13"]
# The real_examples labels have no e-bike, replaced mode or work purpose; stage-program studies e-bike
# Label changes that need transit footprints may make emcommon call the US Census geocoder,
# which test_generate_plots.py does not mock
REPLACED_MODE_CYCLE = ["drove_alone", "bus", "walk", "no_travel"]


def load_entries(path):
    with open(path) as fp:
        return json.load(fp, object_hook=esj.wrapped_object_hook)


def save_for_user(user_id, entries):
    tsdb = edb.get_timeseries_db()
    for entry in entries:
        # Several files share entries; drop _id so users don't overwrite each other
        entry.pop("_id", None)
        entry["user_id"] = user_id
        edb.save(tsdb, entry)


def add_program_labels(user_id):
    tsdb = edb.get_timeseries_db()
    tsdb.update_many({"user_id": user_id, "metadata.key": "manual/mode_confirm", "data.label": "bike"},
                     {"$set": {"data.label": "e-bike"}})
    tsdb.update_many({"user_id": user_id, "metadata.key": "manual/purpose_confirm", "data.label": "library"},
                     {"$set": {"data.label": "work"}})
    mode_confirms = tsdb.find({"user_id": user_id, "metadata.key": "manual/mode_confirm"},
                              {"_id": 0}).sort("data.start_ts", 1)
    for i, entry in enumerate(mode_confirms):
        entry["metadata"]["key"] = "manual/replaced_mode"
        entry["data"]["label"] = REPLACED_MODE_CYCLE[i % len(REPLACED_MODE_CYCLE)]
        tsdb.insert_one(entry)


def input_paths(name):
    # Some users' inputs are split into per-key files, e.g. shankari_2016-06-20.user_inputs.manual_trip_user_input
    exact = {name + suffix for suffix in INPUT_SUFFIXES}
    prefix = name + ".user_inputs."
    return [os.path.join(DATA_DIR, f) for f in sorted(os.listdir(DATA_DIR))
            if f in exact or f.startswith(prefix)]


def inputs_for_user(name):
    entries = []
    for input_path in input_paths(name):
        entries.extend(load_entries(input_path))
    return entries


def user_groups(data_files):
    # Each group is the data files loaded as one user; data_files is sorted, so SAME_USER_FILES stays in order
    group_of = {name: SAME_USER_FILES[0] for name in SAME_USER_FILES}
    groups = {}
    for name in data_files:
        groups.setdefault(group_of.get(name, name), []).append(name)
    return list(groups.values())


def main(input_type):
    etc.configLogging()
    logging.getLogger().setLevel(logging.INFO)
    data_files = sorted(f for f in os.listdir(DATA_DIR)
                        if not any(m in f for m in NON_DATA_MARKERS))
    for names in user_groups(data_files):
        if any(name in EXCLUDED for name in names):
            continue
        inputs = [e for name in names for e in inputs_for_user(name)]
        survey_entries = [e for e in inputs if e["metadata"]["key"] in SURVEY_INPUT_KEYS]
        multilabel_entries = [e for e in inputs if e["metadata"]["key"] not in SURVEY_INPUT_KEYS]
        if input_type == "enketo":
            # Users with only multilabel inputs belong to the multilabel DB; base-only users go in both
            if multilabel_entries and not survey_entries:
                continue
            user_inputs = survey_entries
        else:
            # Users with only survey inputs belong to the enketo DB; users without any inputs stay here
            if survey_entries and not multilabel_entries:
                continue
            user_inputs = multilabel_entries
        user = types.SimpleNamespace(testEmail=names[0])
        etc.createAndFillUUID(user)
        for name in names:
            save_for_user(user.testUUID, load_entries(os.path.join(DATA_DIR, name)))
        save_for_user(user.testUUID, user_inputs)
        if input_type == "multilabel":
            add_program_labels(user.testUUID)
        print(f"Loaded {', '.join(names)} as {user.testUUID} ({input_type}), running pipeline", flush=True)
        # location_smoothing fills gaps with random points; same seed as TestPipelineRealData
        np.random.seed(61297777)
        etc.runIntakePipeline(user.testUUID)


def run_with_local_config(input_type):
    # The server image does not ship study configs; the pipeline downloads them from GitHub.
    # Serve the copy in tests/data/configs for the config URL only, as test_generate_plots.py does.
    study_config = os.environ["STUDY_CONFIG"] + ".nrel-op.json"
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "configs", study_config)
    with open(config_path) as f:
        config_response = types.SimpleNamespace(status_code=200, text=f.read())
    real_get = ecdc.requests.get

    def fake_get(url, *args, **kwargs):
        if url == ecdc.CONFIGS_URL + study_config:
            return config_response
        return real_get(url, *args, **kwargs)

    with mock.patch.object(ecdc.requests, "get", side_effect=fake_get):
        main(input_type)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-type", required=True, choices=["multilabel", "enketo"],
                        help="multilabel: users with mode/purpose confirm inputs (stage-program). "
                             "enketo: users with survey inputs (stage-timeuse)")
    run_with_local_config(parser.parse_args().input_type)

