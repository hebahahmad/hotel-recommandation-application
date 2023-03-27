# core pkg


import streamlit as st
import streamlit.components.v1 as stc

# load EDA

import pandas as pd
from ast import literal_eval
import numpy as np
import nltk

nltk.download('wordnet')
nltk.download('omw-1.4')
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem.wordnet import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel




# Load Our Dataset
@st.cache_data
def load_data(data1):
    data = pd.read_csv("C:\\Users\\heba1\\OneDrive - Grand Canyon University\\Desktop\\hoteldata.csv", delimiter=',')
    data.Hotel_Address = data.Hotel_Address.str.replace("United Kingdom", "UK")
    data["countries"] = data.Hotel_Address.apply(lambda x: x.split(' ')[-1])

    # Now I will split the address and pick the last word in the address to identify the country
    def clean_data(x):
        if isinstance(x, list):
            return [str.lower(i.replace(" ", "")) for i in x]  # cleaning up spaces in the data
        else:
            # Check if director exists. If not, return empty string
            if isinstance(x, str):
                return str.lower(x.replace(" ", ""))
            else:
                return ''

    # Apply clean_data function to your features.
    features = ['Hotel_Name', 'Tags', 'countries']
    for feature in features:
        data[feature] = data[feature].apply(clean_data)

    data.drop(['Additional_Number_of_Scoring',
               'Review_Date', 'Reviewer_Nationality',
               'Negative_Review', 'Review_Total_Negative_Word_Counts',
               'Total_Number_of_Reviews', 'Positive_Review',
               'Review_Total_Positive_Word_Counts',
               'Total_Number_of_Reviews_Reviewer_Has_Given', 'Reviewer_Score',
               'days_since_review', 'lat', 'lng'], 1, inplace=True)

    def impute(column):
        column = column[0]
        if list != type(column):
            return "".join(literal_eval(column))
        else:
            return column

    data["Tags"] = data[["Tags"]].apply(impute, axis=1)
    data['countries'] = data['countries'].str.lower()
    data['Tags'] = data['Tags'].str.lower()
    return data


# Vectorize + Cosine Similarity Matrix
def vectorize_text_to_cosine_mat(data):
    count_vect = CountVectorizer()
    cv_mat = count_vect.fit_transform(data)
    # Get the cosine
    cosine_sim_mat = cosine_similarity(cv_mat)
    return cosine_sim_mat


# Recommendation Sys

@st.cache_data
def get_recommendation(location, description, data,cosine_sim_mat,num_of_rec=5,hotel_indices=1):
    hotel_indices = pd.Series(data.index, index=data['countries']).drop_duplicates()
    # Index of countries
    idx = hotel_indices['countries']
    # Look into the cosine matr for that index
    sim_scores = list(enumerate(cosine_sim_mat[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    selected_countries_indices = [i[0] for i in sim_scores[1:]]
    selected_countries_scores = [i[0] for i in sim_scores[1:]]
    result_df = data.iloc[selected_countries_indices]

    description = description.lower()
    word_tokenize(description)
    stop_words = stopwords.words('english')
    lemm = WordNetLemmatizer()
    filtered = {word for word in description if not word in stop_words}
    filtered_set = set()
    for fs in filtered:
        filtered_set.add(lemm.lemmatize(fs))

    country = data[data['countries'] == location.lower()]
    country = country.set_index(np.arange(country.shape[0]))
    list1 = [];
    list2 = [];
    cos = [];
    for i in range(country.shape[0]):
        temp_token = word_tokenize(country["Tags"][i])
        temp_set = [word for word in temp_token if not word in stop_words]
        temp2_set = set()
        for s in temp_set:
            temp2_set.add(lemm.lemmatize(s))
        vector = temp2_set.intersection(filtered_set)
        cos.append(len(vector))
        temp_set = [word for word in temp_token if not word in stop_words]
        temp2_set = set()
        for s in temp_set:
            temp2_set.add(lemm.lemmatize(s))
        vector = temp2_set.intersection(filtered_set)
        cos.append(len(vector))
    # country['similarity'] = cos
    # country = country.sort_values(by='similarity', ascending=False)
    # country.drop_duplicates(subset='Hotel_Name', keep='first', inplace=True)
    # country.sort_values('Average_Score', ascending=False, inplace=True)
    # country.reset_index(inplace=True)
    result_df['similarity'] = cos
    result_df = result_df.sort_values(by='similarity', ascending=False)
    result_df.drop_duplicates(subset='Hotel_Name', keep='first', inplace=True)
    result_df.sort_values('Average_Score', ascending=False, inplace=True)
    result_df.reset_index(inplace=True)
    final_recommended_hotels = result_df[["Hotel_Name", "Average_Score", "Hotel_Address"]]
    return final_recommended_hotels.head(num_of_rec)


# css style
RESULT_TEMP = """
<div style="width:90%;height:100%;margin:1px;padding:5px;position:relative;border-radius:5px;border-bottom-right-radius: 60px;
box-shadow:0 0 15px 5px #ccc; background-color: #a8f0c6;
  border-left: 5px solid #6c6c6c;">
<h4>{}</h4>
<p style="color:blue;"><span style="color:black;">Hotel_Name::</span>{}</p>
<p style="color:blue;"><span style="color:black;">Average_Score</span><a href="{}",target="_blank">Link</a></p>

<p style="color:blue;"><span style="color:black;"> Hotel_Address:</span>{}</p>
</div>
"""


@st.cache_data
def search_term_if_not_found(term, data):
    result_df = data[data['Hotel_Name', "Average_Score", "Hotel_Address"].str.contains(term)]
    return result_df


def main():
    st.write("Hotel Recommendation App")
    menu = ["Recommend", "About"]
    choice = st.sidebar.selectbox("Menu", menu)
    data = load_data("data1/hoteldata.csv")

    if choice == "Recommend":
        st.write("Recommend Hotels")
        cosine_sim_mat = vectorize_text_to_cosine_mat(data)
        location = st.selectbox("What country would you like to visit",["the Netherlands","UK "," France"," Italy"])

        while True:

            search_term1 = st.text_input("I asked,what are you planning to do on your trip?", key="1")
            search_term2 = st.text_input("How long would you like to stay?", key="2")
            search_term3 = st.selectbox("Are you ",["a couple", "a solo traveler", "a group", " a family"])
            search_term4 = st.text_input("What type of room do you want?", key="4")
            # cosine_sim_mat = vectorize_text_to_cosine_mat(data['Tags'])
            if search_term1 or search_term2 or search_term3 or search_term4 == 0:
                break
        description = (search_term1 + "," + search_term2 + ',' + search_term3 + ',' + search_term4 + '.')
        num_of_rec = st.number_input("Number", 4, 10, 5)
        if st.button("Recommend"):
            #if location or description is not None:
                #try:
                    results = get_recommendation(location, description, data, cosine_sim_mat ,num_of_rec=5,hotel_indices=1)
                    with st.expander("Results as JSON"):
                        results_json = results.to_dict('index')
                        st.write(results_json)

                    for row in results.iterrows():
                        rec_hotel = row[1][0]
                        rec_reviews = row[1][1]
                        rec_address = row[1][2]

                        stc.html(RESULT_TEMP.format(rec_hotel, rec_reviews, rec_address), height=350)
                #except:
                    #results = "Not Found"
                    #st.write(results)


    else:
        st.write("About")
        st.text("Built with Streamlit & Pandas")


if __name__ == '__main__':
    main()

