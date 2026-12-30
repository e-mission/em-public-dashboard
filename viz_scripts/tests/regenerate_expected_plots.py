# Test-only: regenerate the expected summary statistics and plot outputs from the test databases.
# TEST_STUDY is required (program or timeuse) and selects the study; its database must already be restored on the db server.
# Runs as the last step of docker-compose.recreate-test-exp.yml. To run it by hand in the docker-compose.tests.yml
# stack from saved-notebooks/tests:
#   TEST_STUDY=timeuse PYTHONPATH=/usr/src/app python regenerate_expected_plots.py
import json
import re
import shutil

import pymongo

import test_generate_plots as tgp


def main():
    url = tgp.get_test_db_url()
    with pymongo.MongoClient(url) as client:
        if tgp.TEST_DB not in client.list_database_names():
            raise SystemExit(f"{tgp.TEST_DB} is not on the database server; restore it before regenerating")
        stats = tgp.compute_summary_statistics(client[tgp.TEST_DB])
    with open(tgp.EXPECTED_STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Wrote {tgp.EXPECTED_STATS_FILE}")

    start, _ = tgp.run_generate_plots(url)

    generated = sorted(p for p in tgp.PLOTS_DIR.iterdir()
                       if p.suffix == ".txt" and p.stat().st_mtime >= start - 1)
    tgp.EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    for old in tgp.EXPECTED_DIR.iterdir():
        old.unlink()
    for p in generated:
        shutil.copy2(p, tgp.EXPECTED_DIR)
    print(f"Wrote {len(generated)} expected outputs to {tgp.EXPECTED_DIR}; review them with git diff")


if __name__ == "__main__":
    main()
