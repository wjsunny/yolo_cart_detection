import streamlit as st

st.set_page_config(page_title="Parking Detection App", layout="wide")
pg = st.navigation(
    [st.Page("./pages/train.py", title="Train", url_path="train"),
    st.Page("./pages/parking1.py", title="Parking Station 1", url_path="parking1", default=True),
    st.Page("./pages/parking2.py", title="Parking Station 2", url_path="parking2")
    ],
    position='top'
)
pg.run()