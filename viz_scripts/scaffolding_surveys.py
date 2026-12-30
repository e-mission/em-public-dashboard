import re
import urllib.request
import numpy as np
import pandas as pd
import xml.dom.minidom as minidom

#input: list of survey names from the config, and the survey config (survey_info)
#output: list of links to the sheets where questions/answers are
#will run n surveys times
def get_sheet_links(survey_list, survey_info):
    sheet_list = {}
    for name in survey_list:
        form_path = survey_info['surveys'][name]['formPath']
        #THIS ASSUMES THE FILENAME IS THE SAME AS THE FORM PATH BUT WITH xml FILE TYPE
        l_path = form_path.split('.')
        l_path[-1] = 'xml'
        s = '.'
        sheet_path = s.join(l_path)
        sheet_list[name] = sheet_path

    return sheet_list

#input: list of urls for the survey xlsx files
#output: two dictionaries to translate the ?s/ans
#opt_dict is nested as survey -> question -> value -> label, since the same value (e.g. "1") can mean different things in different questions
#quest_dict is nested as survey -> question -> question text
#will run n surveys times
def build_dictionaries(sheet_list):
    opt_dict = {}
    quest_dict = {}

    for survey_name in sheet_list:
        url = sheet_list[survey_name]
        result = urllib.request.urlopen(url)
        doc = minidom.parse(result)
        itext = get_itext_texts(doc)

        #nested dictionaries to keep surveys grouped
        survey_questions = {}
        survey_options = {}

        labels = doc.getElementsByTagName("label")
        for label in labels:
            if(bool(label.parentNode.getAttribute("ref"))):
                #label appearance = not a question?
                #nodeName input -- to word cloud as a later addition?
                if label.parentNode.getAttribute("appearance") != "label" and label.parentNode.nodeName != "input":
                    survey_questions[str(label.parentNode.getAttribute("ref").split('/')[-1])] = get_label_text(label, itext)

            if label.parentNode.nodeName == 'item':
                question = str(label.parentNode.parentNode.getAttribute("ref").split('/')[-1])
                options = survey_options.setdefault(question, {})
                if label.parentNode.parentNode.getAttribute("appearance") == "likert":
                    if label.parentNode.getElementsByTagName("value")[0].firstChild.data not in options.keys():
                        #use labels if not a dash and numbers if it is a dash?
                        text = get_label_text(label, itext)
                        if text == "-":
                            options[label.parentNode.getElementsByTagName("value")[0].firstChild.data] = label.parentNode.getElementsByTagName("value")[0].firstChild.data
                        else:
                            options[label.parentNode.getElementsByTagName("value")[0].firstChild.data] = text + ' (' + label.parentNode.getElementsByTagName("value")[0].firstChild.data + ')'
                elif label.parentNode.getElementsByTagName("value"):
                    if label.parentNode.getElementsByTagName("value")[0].firstChild.data not in options.keys():
                        options[label.parentNode.getElementsByTagName("value")[0].firstChild.data] = get_label_text(label, itext)
                elif label.parentNode.getElementsByTagName("name"):
                    if label.parentNode.getElementsByTagName("name")[0].firstChild.data not in options.keys():
                        options[label.parentNode.getElementsByTagName("name")[0].firstChild.data] = get_label_text(label, itext)

        opt_dict[survey_name] = survey_options
        quest_dict[survey_name] = survey_questions

    return opt_dict, quest_dict


#input: parsed XForm document
#output: map of itext id -> text from the default translation in the <itext> block
#(labels in forms exported by ODK/XLSForm are often jr:itext references, not inline text)
def get_itext_texts(doc):
    itext = {}
    translations = doc.getElementsByTagName("translation")
    default = [t for t in translations if t.getAttribute("default") == "true()"]
    for translation in (default or translations[:1]):
        for text in translation.getElementsByTagName("text"):
            values = text.getElementsByTagName("value")
            if values and values[0].firstChild is not None:
                itext.setdefault(text.getAttribute("id"), values[0].firstChild.data)
    return itext


#input: a <label> element, either with inline text or with a jr:itext('id') reference
#output: the label text
def get_label_text(label, itext):
    if label.firstChild is not None:
        return label.firstChild.data
    match = re.match(r"jr:itext\('(.+)'\)$", label.getAttribute("ref"))
    if match is None or match.group(1) not in itext:
        raise ValueError(f"Cannot resolve label {label.getAttribute('ref')!r}")
    return itext[match.group(1)]


def get_response_to_normalize(row):
    data_key = list(row.user_input['trip_user_input']['data']['jsonDocResponse'].keys())[0]
    response = row.user_input['trip_user_input']['data']['jsonDocResponse'][data_key]

    return response

#input: dataframe containing all trips that have non-blank user_input
#output: dataframe with questions in the columns and answers in the rows
#for loop will run n survey responses times (this could get big!)
def create_trip_survey_dataframe(df_trips_w_surveys):
    df = df_trips_w_surveys.reset_index()

    #normalize the survey responses
    normalized_responses = pd.json_normalize(df.apply(get_response_to_normalize, axis=1))
    normalized_responses['survey_name'] = df['survey_name']
    normalized_responses['user_id'] = df['user_id']

    #update the column names
    rename_nests = {}
    for col in normalized_responses.columns:
        rename_nests[col] = col.split('.')[-1]

    normalized_responses = normalized_responses.rename(columns=rename_nests)

    return normalized_responses

#input: list of labels that will end up on the chart
#output: translated to readable list, with multiples handled
#the for loop will run n times, where num_options <= n < all possible combinations of options
#if people are selecting many different combinations, could be large
def translate_options(label, opt_dict):
    try:
        l_labels = str(label).split(" ")
        for k in range(len(l_labels)):
            try:
                #workaround for the case wher we had "5.0" and need "5"
                l_labels[k] = opt_dict[str(int(float(l_labels[k])))]
            except:
                l_labels[k] = opt_dict[l_labels[k]]
        sep = "\n"

        final = sep.join(l_labels)

        return final
    except:
        return label #probably a row without an answer

#input: all survey responses, the survey name, the question column, and the option translations
#output: counts of responses per translated option, ordered as in opt_dict (blank answers dropped)
def get_plot_df(df_responses, survey_name, quest_name, opt_dict):
    quest_frame = df_responses.copy()
    quest_frame = quest_frame[quest_frame['survey_name'] == survey_name]
    quest_frame[quest_name].replace('', np.nan, inplace=True)  # no-op under pandas 3 (chained assignment); blanks are removed by the reindex below, and quest_frame is not returned
    quest_frame.dropna(subset=[quest_name], inplace=True)

    quest_opts = opt_dict[survey_name].get(quest_name, {})
    quest_frame[quest_name] = quest_frame[quest_name].apply(lambda x: translate_options(x, quest_opts))

    plot_df = quest_frame.groupby(['survey_name', quest_name]).count().reset_index()
    plot_df = plot_df[plot_df['survey_name'] == survey_name]
    plot_df = plot_df.set_index(quest_name)[['start']]
    plot_df = plot_df.reindex(quest_opts.values()).dropna() #ordered, as for likert
    return plot_df
