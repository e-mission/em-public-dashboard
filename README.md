# A simple dashboard for e-mission

[![Dashboard tests on pushes to main](https://github.com/e-mission/em-public-dashboard/actions/workflows/test_with_docker.yml/badge.svg?branch=main&event=push)](https://github.com/e-mission/em-public-dashboard/actions/workflows/test_with_docker.yml?query=branch%3Amain+event%3Apush)

Issues: Since this repository is part of a larger project, all issues are tracked in the central docs repository. If you have a question, as suggested by the open source guide, please file an issue instead of sending an email. Since issues are public, other contributors can try to answer the question and benefit from the answer.

## Development

We use docker images for the software dependencies since we will not be modifying them here.

So the steps are:

#### Launch dev environment

```
$ docker-compose -f docker-compose.dev.yml  up
Creating network "em-public-dashboard_emission" with the default driver
Creating em-public-dashboard_db_1 ... done
Creating em-public-dashboard_plot-gen_1  ... done
Creating em-public-dashboard_dashboard_1 ... done
...
dashboard_1  | Starting up http-server, serving ./
dashboard_1  | Available on:
dashboard_1  |   http://127.0.0.1:8080
dashboard_1  |   http://172.25.0.3:8080
dashboard_1  | Hit CTRL-C to stop the server
...
notebook-server_1  |
notebook-server_1  |     To access the notebook, open this file in a browser:
notebook-server_1  |         file:///root/.local/share/jupyter/runtime/nbserver-22-open.html
notebook-server_1  |     Or copy and paste one of these URLs:
notebook-server_1  |         http://f8317197efaf:8888/?token=5cfd541b7461a47310c9c8aaa4114f921457a6f17b8ca159
notebook-server_1  |      or http://127.0.0.1:8888/?token=5cfd541b7461a47310c9c8aaa4114f921457a6f17b8ca159
...
```

#### Test the frontend install

Go to http://localhost:3274/ to see the front-end. Note that the port is *3274*
instead of the *8080* in the logs, since we remap it as part of the docker-compose.

#### Test the notebook install

Use the notebook URL from the console but change `8888` to `47962`

```
http://127.0.0.1:8888/?token=<token>
```

becomes

```
http://127.0.0.1:47962/?token=<token>
```

#### Load some data

https://github.com/e-mission/e-mission-server/#quick-start

There are multiple sources listed there, or you can use the mongodump from:
https://github.com/asiripanich/emdash#loading-test-data

#### Loading data from a mongodump

We have a helper script to load data directly from a mongodump.

```
$ bash viz_scripts/docker/load_mongodump.sh <mongodump_file>
```

Note that this expects a standard setup with:
- this repository checked out under the `em-public-dashboard` directory, which makes the database name `em-public-dashboard_db_1`
- the incoming mongodump is in tar gz format. This should be true of all canbikeco dumps, you may need to change the `tar xvf` to `unzip` otherwise.  The mongo container typically doesn't have zip installed, so using tar is more portable.

## Working with `docker compose` and `.gitignore`

### Using `docker compose`

When working with `docker compose`, it's generally recommended to avoid committing changes to the `docker-compose.dev.yml` file, especially if you're running the `./load_mongodump <dump tar>` script. This file is typically configured to work in a specific way for your development environment, and changes might not be applicable or useful for others working on the same project.

### `.gitignore` Configuration

To streamline your workflow, we have added the `docker-compose.dev.yml` file to the `.gitignore` file. This means that by default, changes to `docker-compose.dev.yml` will not be tracked by Git. This setup helps to avoid unnecessary commits and ensures that your `docker-compose.dev.yml` remains consistent with the intended configuration for the project.

### Committing Changes to `docker-compose.dev.yml`

If you do need to make changes to `docker-compose.dev.yml` and want to commit those changes, you can override the ignore settings by using the following Git command:

```bash
git add -f docker-compose.dev.yml
```

**If you have a non-standard setup, please use your expertise to change the script appropriately.**

#### Happy visualizations!

Look at the existing notebooks for examples on how to start.
In particular, before you check in, please make sure that you are reading
inputs correctly, because otherwise, no metrics will be generated.

### Design decisions

Dashboards! They are fairly essential for user acceptance, but there are many options to build them.
And the choice of the technology stack for them is particularly fraught.
And for community projects, especially outside computer stack, choosing a technology stack ensures that half your collaborators cannot access it.
For example, choosing python will cause R users to balk and vice versa.
And there is although contributors can write some javascript, picking a charting library again steepens the learning curve.

So we are going to use a simple and stupid dashboard.
This will consist of a reactive grid layout
(e.g. https://strml.github.io/react-grid-layout/examples/15-drag-from-outside.html)
served by a simple static express server following the instructions at
https://www.thoughts-in-motion.com/articles/creating-a-static-web-server-with-node-js-and-express/

The grid layout will display static, pre-generated images using whatever program the user wishes.
The program should take the time range as input and generate a static image shared with the express server.
We have included python examples using ipython notebook and simple python scripts for the following metrics:

- mode share (notebook)
- purpose share (notebook)
- total number of trips per day (python)

In order to get the prototype out, there are a lot of shortcuts. We can revisit
this later if there is sufficient interest/funding.

- Using gridster (https://github.com/dsmorse/gridster.js/) and bootstrap instead of react
- Use a pre-built node image with an install of http-server instead of express
- Using a mounted volume instead of building a custom docker image to make deployment easier
- Using the e-mission server codebase to generate graphs instead of a REST API

The one part where we are NOT cutting corners is in the parts where we expect
contributions from others. We are going to build in automated tests for that
part to ensure non-bitrotted code.

## Tests

### Running the tests

```
$ docker compose -f docker-compose.tests.yml run --build --rm notebook-server
$ docker compose -f docker-compose.tests.yml down -v
```

This is what CI runs. The `db-restore` service loads both `viz_scripts/tests/data/openpath_stage_program.tar.gz` and
`openpath_stage_timeuse.tar.gz` with `mongorestore` before the tests start. `test_generate_plots.py` runs twice: once against
`openpath_stage_program` (`TEST_STUDY=program`) and once against `openpath_stage_timeuse` (`TEST_STUDY=timeuse`). For each
study it checks summary statistics of that database, runs `bin/generate_plots.py` on it, and compares the outputs with
`viz_scripts/tests/data/expected_plots_<study>`.
The test stack uses its own throwaway database and `/plots` directory, so it does not touch your dev data or local `plots/`.

The production, development, test and data-regeneration stacks share dashboard
image, frontend runtime, MongoDB and healthcheck definitions in
`docker-compose.images.yml`. Each stack defines its own notebook runtime
environment, command and mounts. The dashboard test image extends the
production image and includes the server's `emission` package from the
published `e-mission-server:v5.0.1-test` image. Development, tests and data
regeneration mount `viz_scripts`, so scripts and tests run against local
changes.

The tests use the local copy of the `stage-program` config in `viz_scripts/tests/data/configs`, not the one on GitHub.
If `viz_scripts/conf/storage/db.conf` exists, it overrides `DB_HOST` and the plot test fails; remove it before running the tests.

### Regenerating the test data

Only do this when you intend to change the test data or the expected outputs, and review the results with `git diff`.

- To rebuild both dumps from the server's `real_examples` (e.g. after editing `viz_scripts/tests/create_test_db.py`):
   ```
   $ docker compose -f docker-compose.recreate-test-exp.yml up --build --exit-code-from create create
   $ docker compose -f docker-compose.recreate-test-exp.yml up --build --exit-code-from dump dump
   $ docker compose -f docker-compose.recreate-test-exp.yml down -v
   ```
  `create` loads the MULTILABEL DB (`openpath_stage_program`, tested with `stage-program`) and then the ENKETO DB
  (`openpath_stage_timeuse`, tested with `stage-timeuse`), and `dump` writes both `.tar.gz` files.
- To regenerate the expected summary statistics and plot outputs from the MULTILABEL dump:
   ```
   $ docker compose -f docker-compose.recreate-test-exp.yml run --build --rm regenerate
   $ docker compose -f docker-compose.recreate-test-exp.yml down -v
   ```
  The `regenerate` service reads the `dump-multilabel` output. To rebuild only one dump, run its create step and then its dump step:
   ```
   $ docker compose -f docker-compose.recreate-test-exp.yml up --build --exit-code-from create-multilabel create-multilabel
   $ docker compose -f docker-compose.recreate-test-exp.yml up --build --exit-code-from dump-multilabel dump-multilabel
   $ docker compose -f docker-compose.recreate-test-exp.yml down -v
   ```
  (Use `create-timeuse` and `dump-timeuse` the same way for the ENKETO dump.)
  `create_test_db.py` routes each real example by its inputs: MULTILABEL inputs (`manual/mode_confirm`, `manual/purpose_confirm`) go to
  `openpath_stage_program.tar.gz` (tested with `stage-program`), and survey inputs (`manual/trip_user_input` etc.) go to
  `openpath_stage_timeuse.tar.gz` (tested with `stage-timeuse`). Base-only examples go into both. `shankari_2016-01-12` and
  `shankari_2016-01-13` load as one user, and `shankari_2023-04-14` is excluded from both, because their pipelines need Overpass queries
  missing from the cached fixtures.
- To regenerate only the expected values from the existing dump (e.g. after an intentional change to the plots):
   ```
   $ docker compose -f docker-compose.tests.yml run --build --rm notebook-server bash -c \
       "source setup/activate.sh && cd saved-notebooks/tests && TEST_STUDY=program PYTHONPATH=/usr/src/app python regenerate_expected_plots.py"
   $ docker compose -f docker-compose.tests.yml down -v
   ```

Commit the dump, `expected_summary_statistics_<study>.json` and `expected_plots_<study>/` together, where `<study>` is `program` or `timeuse`.

## Trobleshooting Tips

Please be sure you are running analysis notebooks through the notebook server, not another avenue such as VScode, this is to prevent dependency issues. 

You may need to increase the resources avaliable to Docker if:
- the dataset is large
- you believe you've loaded the data but there is none when running the notebooks
- the notebook can't connect to the database
- when you try and start the container for the database it exits with code 14

## Large Dataset Workaround

This is not the standard method of loading data, and we are not reccomending this method or promising that it will work, but the following has worked for us in order to cut down on resources required in order to work with a large dataset in a pinch.

1. unpack the zipped files in your local file system
2. copy the `stage_analysis`, `stage_profiles`, and `stage_uuids` files into the mongo docker container
3. place the files in a `tmp/dump/Stage_database` folder
4. from the command line in `tmp`, run a `mongorestore`

This process restores the most basic files, reducing size, but also the analysis that will be possible. Using the script to restore all of the data is the reccomended method. These steps may be helpful if the dataset is larger than your machine can handle. 
