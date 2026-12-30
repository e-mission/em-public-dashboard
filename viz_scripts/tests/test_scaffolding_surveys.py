import importlib
import pandas as pd

# Dynamically import saved-notebooks.scaffolding_surveys
scaffolding_surveys = importlib.import_module('saved-notebooks.scaffolding_surveys')

class TestGetSheetLinks:
    def test_get_sheet_links_replaces_extension(self):
        survey_info = {'surveys': {
            'TripConfirmSurvey': {'formPath': 'forms/trip_confirm.xlsx'},
            'OtherSurvey': {'formPath': 'forms/other.v2.xlsx'},
        }}
        links = scaffolding_surveys.get_sheet_links(
            ['TripConfirmSurvey', 'OtherSurvey'], survey_info)
        assert links == {
            'TripConfirmSurvey': 'forms/trip_confirm.xml',
            'OtherSurvey': 'forms/other.v2.xml',
        }

    def test_get_sheet_links_only_listed_surveys(self):
        survey_info = {'surveys': {
            'UserProfileSurvey': {'formPath': 'forms/profile.xlsx'},
            'TripConfirmSurvey': {'formPath': 'forms/trip_confirm.xlsx'},
        }}
        links = scaffolding_surveys.get_sheet_links(['TripConfirmSurvey'], survey_info)
        assert links == {'TripConfirmSurvey': 'forms/trip_confirm.xml'}

class TestTranslateOptions:
    opt_dict = {'1': 'Very bad (1)', '2': 'Bad (2)', '3': 'Neutral (3)'}

    def test_translate_options_single(self):
        assert scaffolding_surveys.translate_options('2', self.opt_dict) == 'Bad (2)'

    def test_translate_options_multiple_joined_by_newline(self):
        assert scaffolding_surveys.translate_options('1 3', self.opt_dict) == \
            'Very bad (1)\nNeutral (3)'

    def test_translate_options_float_string(self):
        # "2.0" must be looked up as "2"
        assert scaffolding_surveys.translate_options('2.0', self.opt_dict) == 'Bad (2)'

    def test_translate_options_unknown_returns_label(self):
        # rows without an answer (or unmapped values) are returned unchanged
        assert scaffolding_surveys.translate_options(None, self.opt_dict) is None
        assert scaffolding_surveys.translate_options('9', self.opt_dict) == '9'

class TestCreateTripSurveyDataframe:
    def test_create_trip_survey_dataframe_flattens_and_renames(self):
        trips = pd.DataFrame({
            'user_id': ['u1', 'u2'],
            'survey_name': ['S1', 'S2'],
            'user_input': [
                {'trip_user_input': {'data': {'jsonDocResponse': {
                    'k1': {'mode': 'walk', 'details': {'purpose': 'work'}}}}}},
                {'trip_user_input': {'data': {'jsonDocResponse': {
                    'k2': {'mode': 'bike'}}}}},
            ],
        })
        responses = scaffolding_surveys.create_trip_survey_dataframe(trips)
        # nested keys are renamed to their last component
        assert 'purpose' in responses.columns
        assert 'details.purpose' not in responses.columns
        assert list(responses['mode']) == ['walk', 'bike']
        assert list(responses['survey_name']) == ['S1', 'S2']
        assert list(responses['user_id']) == ['u1', 'u2']
        assert responses['purpose'].iloc[0] == 'work'
        assert pd.isna(responses['purpose'].iloc[1])

class TestGetPlotDf:
    def test_get_plot_df_counts_translated_options_in_opt_dict_order(self):
        responses = pd.DataFrame({
            'survey_name': ['S1', 'S1', 'S1', 'S1', 'S2'],
            'start': ['t1', 't2', 't3', 't4', 't5'],
            'q1': ['1', '2', '2', '3', '1'],
        })
        # reversed on purpose, so the order must come from opt_dict, not from groupby
        opt_dict = {'S1': {'q1': {'2': 'Good (2)', '1': 'Bad (1)'}}}
        plot_df = scaffolding_surveys.get_plot_df(responses, 'S1', 'q1', opt_dict)
        assert list(plot_df.index) == ['Good (2)', 'Bad (1)']
        assert list(plot_df['start']) == [2, 1]

    def test_get_plot_df_drops_blank_answers_and_other_surveys(self):
        responses = pd.DataFrame({
            'survey_name': ['S1', 'S1', 'S2'],
            'start': ['t1', 't2', 't3'],
            'q1': ['1', '', '1'],
        })
        opt_dict = {'S1': {'q1': {'1': 'Bad (1)'}}}
        plot_df = scaffolding_surveys.get_plot_df(responses, 'S1', 'q1', opt_dict)
        assert list(plot_df.index) == ['Bad (1)']
        assert list(plot_df['start']) == [1]

    def test_get_plot_df_all_blank_answers_returns_empty(self):
        responses = pd.DataFrame({
            'survey_name': ['S1', 'S1'],
            'start': ['t1', 't2'],
            'q1': ['', ''],
        })
        plot_df = scaffolding_surveys.get_plot_df(responses, 'S1', 'q1', {'S1': {'q1': {'1': 'Bad (1)'}}})
        assert len(plot_df) == 0

class TestBuildDictionaries:
    # Mock ODK/XForm sheets, served via file:// URLs so urlopen reads them locally
    select_form = """<?xml version="1.0"?>
<h:html xmlns="http://www.w3.org/2002/xforms" xmlns:h="http://www.w3.org/1999/xhtml">
  <h:head><h:title>Test survey</h:title></h:head>
  <h:body>
    <select ref="/data/travel_mode">
      <label>What modes?</label>
      <item><label>Walk</label><value>Walk</value></item>
      <item><label>Bicycle</label><value>Bike</value></item>
    </select>
    <select1 ref="/data/total_people">
      <label>Total people</label>
      <item><label>Just me</label><value>1</value></item>
      <item><label>2 Travelers</label><value>2</value></item>
    </select1>
    <select1 appearance="likert" ref="/data/satisfaction">
      <label>How satisfied?</label>
      <item><label>Very bad</label><value>4</value></item>
      <item><label>-</label><value>5</value></item>
    </select1>
    <input ref="/data/parking_cost"><label>Parking cost</label></input>
  </h:body>
</h:html>
"""

    other_form = """<?xml version="1.0"?>
<h:html xmlns="http://www.w3.org/2002/xforms" xmlns:h="http://www.w3.org/1999/xhtml">
  <h:head><h:title>Other survey</h:title></h:head>
  <h:body>
    <select1 ref="/data/other">
      <label>Other question</label>
      <item><label>Example</label><value>X</value></item>
    </select1>
  </h:body>
</h:html>
"""

    def test_build_dictionaries_options_and_questions(self, tmp_path):
        form = tmp_path / "trip.xml"
        form.write_text(self.select_form)
        opt_dict, quest_dict = scaffolding_surveys.build_dictionaries(
            {'TripSurvey': form.as_uri()})

        assert opt_dict == {'TripSurvey': {
            'travel_mode': {'Walk': 'Walk', 'Bike': 'Bicycle'},
            'total_people': {'1': 'Just me', '2': '2 Travelers'},
            # likert options are labelled with their value; "-" maps the value to itself
            'satisfaction': {'4': 'Very bad (4)', '5': '5'},
        }}
        # input fields (parking_cost) are not questions
        assert quest_dict == {'TripSurvey': {
            'travel_mode': 'What modes?',
            'total_people': 'Total people',
            'satisfaction': 'How satisfied?',
        }}

    # Modeled on the 5-point likert questions in survey_resources/dfc-fermata/fermata-onboarding-v0.xml
    likert_form = """<?xml version="1.0"?>
<h:html xmlns="http://www.w3.org/2002/xforms" xmlns:h="http://www.w3.org/1999/xhtml">
  <h:head><h:title>Likert survey</h:title></h:head>
  <h:body>
    <select1 appearance="likert" ref="/data/ev_ready">
      <label>You have enough information to operate an EV.</label>
      <item><label>Disagree</label><value>1</value></item>
      <item><label>-</label><value>2</value></item>
      <item><label>Neutral</label><value>3</value></item>
      <item><label>-</label><value>4</value></item>
      <item><label>Agree</label><value>5</value></item>
    </select1>
  </h:body>
</h:html>
"""

    itext_likert_form = """<?xml version="1.0"?>
<h:html xmlns="http://www.w3.org/2002/xforms" xmlns:h="http://www.w3.org/1999/xhtml" xmlns:jr="http://openrosa.org/javarosa">
  <h:head>
    <h:title>Itext survey</h:title>
    <model>
      <itext>
        <translation default="true()" lang="English (en)">
          <text id="/data/ev_ready:label"><value>You have enough information to operate an EV.</value></text>
          <text id="/data/ev_ready/1:label"><value>Disagree</value></text>
          <text id="/data/ev_ready/2:label"><value>-</value></text>
          <text id="/data/ev_ready/3:label"><value>Neutral</value></text>
        </translation>
      </itext>
    </model>
  </h:head>
  <h:body>
    <select1 appearance="likert" ref="/data/ev_ready">
      <label ref="jr:itext('/data/ev_ready:label')"/>
      <item><label ref="jr:itext('/data/ev_ready/1:label')"/><value>1</value></item>
      <item><label ref="jr:itext('/data/ev_ready/2:label')"/><value>2</value></item>
      <item><label ref="jr:itext('/data/ev_ready/3:label')"/><value>3</value></item>
    </select1>
  </h:body>
</h:html>
"""

    def test_build_dictionaries_likert_options(self, tmp_path):
        form = tmp_path / "likert.xml"
        form.write_text(self.likert_form)
        opt_dict, quest_dict = scaffolding_surveys.build_dictionaries(
            {'LikertSurvey': form.as_uri()})

        # labelled points show "label (value)"; "-" points fall back to the bare value
        assert opt_dict == {'LikertSurvey': {'ev_ready': {
            '1': 'Disagree (1)',
            '2': '2',
            '3': 'Neutral (3)',
            '4': '4',
            '5': 'Agree (5)',
        }}}
        assert quest_dict == {'LikertSurvey': {'ev_ready': 'You have enough information to operate an EV.'}}

    def test_build_dictionaries_resolves_itext_labels(self, tmp_path):
        # ODK/XLSForm exports (e.g. dfc-fermata/fermata-onboarding-v0.xml) reference text in <itext>
        form = tmp_path / "itext.xml"
        form.write_text(self.itext_likert_form)
        opt_dict, quest_dict = scaffolding_surveys.build_dictionaries(
            {'ItextSurvey': form.as_uri()})

        assert opt_dict == {'ItextSurvey': {'ev_ready': {
            '1': 'Disagree (1)',
            '2': '2',
            '3': 'Neutral (3)',
        }}}
        assert quest_dict == {'ItextSurvey': {'ev_ready': 'You have enough information to operate an EV.'}}

    def test_build_dictionaries_groups_questions_by_survey(self, tmp_path):
        form = tmp_path / "trip.xml"
        form.write_text(self.select_form)
        other = tmp_path / "other.xml"
        other.write_text(self.other_form)
        opt_dict, quest_dict = scaffolding_surveys.build_dictionaries(
            {'TripSurvey': form.as_uri(), 'OtherSurvey': other.as_uri()})

        assert set(quest_dict.keys()) == {'TripSurvey', 'OtherSurvey'}
        assert quest_dict['OtherSurvey'] == {'other': 'Other question'}
        assert opt_dict['OtherSurvey'] == {'other': {'X': 'Example'}}
        assert opt_dict['TripSurvey']['travel_mode']['Walk'] == 'Walk'

    def test_build_dictionaries_same_value_in_different_questions(self, tmp_path):
        # the same value ("1") means different things in different questions, e.g. parking codes and party size
        form = """<?xml version="1.0"?>
<h:html xmlns="http://www.w3.org/2002/xforms" xmlns:h="http://www.w3.org/1999/xhtml">
  <h:head><h:title>Collision survey</h:title></h:head>
  <h:body>
    <select1 ref="/data/parking_location">
      <label>Where did you park?</label>
      <item><label>Street</label><value>1</value></item>
    </select1>
    <select1 ref="/data/total_people">
      <label>Total people</label>
      <item><label>Just me</label><value>1</value></item>
    </select1>
  </h:body>
</h:html>
"""
        path = tmp_path / "collision.xml"
        path.write_text(form)
        opt_dict, _ = scaffolding_surveys.build_dictionaries({'CollisionSurvey': path.as_uri()})

        assert opt_dict == {'CollisionSurvey': {
            'parking_location': {'1': 'Street'},
            'total_people': {'1': 'Just me'},
        }}
        assert scaffolding_surveys.translate_options('1', opt_dict['CollisionSurvey']['parking_location']) == 'Street'
        assert scaffolding_surveys.translate_options('1', opt_dict['CollisionSurvey']['total_people']) == 'Just me'
