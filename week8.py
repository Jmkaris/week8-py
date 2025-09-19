# app.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from wordcloud import WordCloud

# -----------------------------------
# Load dataset
# -----------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("metadata.csv")
    # Clean publish_time column
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['year'] = df['publish_time'].dt.year
    # Create abstract word count
    df['abstract_word_count'] = df['abstract'].fillna("").apply(lambda x: len(x.split()))
    return df

df = load_data()

# -----------------------------------
# Streamlit UI
# -----------------------------------
st.title("📊 CORD-19 Research Papers Explorer")
st.write("A simple analysis and visualization of COVID-19 research metadata.")

# Sidebar filters
st.sidebar.header("Filters")
year_range = st.sidebar.slider("Select publication year range",
                               int(df['year'].min()) if df['year'].notnull().any() else 2019,
                               int(df['year'].max()) if df['year'].notnull().any() else 2022,
                               (2020, 2021))
top_n_journals = st.sidebar.slider("Top N Journals", 5, 20, 10)

# Filtered data
filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

# -----------------------------------
# Data Overview
# -----------------------------------
st.subheader("Dataset Overview")
st.write(f"Total records: {df.shape[0]:,}")
st.write(filtered_df.head())

# Missing values
st.subheader("Missing Values (Top 10 columns)")
st.write(df.isnull().sum().sort_values(ascending=False).head(10))

# -----------------------------------
# Publications by Year
# -----------------------------------
st.subheader("Publications Over Time")
year_counts = df['year'].value_counts().sort_index()
fig, ax = plt.subplots()
sns.barplot(x=year_counts.index, y=year_counts.values, ax=ax, palette="viridis")
ax.set_title("Publications by Year")
ax.set_xlabel("Year")
ax.set_ylabel("Count")
st.pyplot(fig)

# -----------------------------------
# Top Journals
# -----------------------------------
st.subheader(f"Top {top_n_journals} Journals")
top_journals = filtered_df['journal'].value_counts().head(top_n_journals)
fig, ax = plt.subplots()
sns.barplot(y=top_journals.index, x=top_journals.values, ax=ax, palette="mako")
ax.set_title(f"Top {top_n_journals} Journals ({year_range[0]}–{year_range[1]})")
ax.set_xlabel("Paper Count")
ax.set_ylabel("Journal")
st.pyplot(fig)

# -----------------------------------
# Word Cloud of Titles
# -----------------------------------
st.subheader("Most Frequent Words in Titles")
text = " ".join(filtered_df['title'].dropna().astype(str))
if text.strip():
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)
else:
    st.write("⚠️ No titles available for the selected range.")

# -----------------------------------
# Source Distribution
# -----------------------------------
st.subheader("Distribution by Source")
source_counts = filtered_df['source_x'].value_counts().head(10)
fig, ax = plt.subplots()
sns.barplot(y=source_counts.index, x=source_counts.values, ax=ax, palette="coolwarm")
ax.set_title("Top Sources")
ax.set_xlabel("Paper Count")
ax.set_ylabel("Source")
st.pyplot(fig)

# -----------------------------------
# Insights
# -----------------------------------
st.subheader("Key Insights")
st.markdown(f"""
- The dataset spans from **{df['year'].min()} to {df['year'].max()}**.  
- Peak research activity occurred around **{year_counts.idxmax()}** with {year_counts.max():,} papers.  
- The most active journals in the selected range are shown above.  
- Word cloud highlights the most common keywords in paper titles.  
""")
