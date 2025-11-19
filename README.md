# Aerial Object Classification & Detection

Contents:
- notebooks/ : Jupyter notebooks for EDA, Custom CNN, Transfer Learning, YOLOv8 (skeletons with runnable code cells)
- streamlit_app/ : Streamlit app for classification (streamlit_app.py)
- scripts/ : Training & utility scripts
- utils/ : Helper modules for data preparation
- requirements.txt : Python dependencies
- Project Title (6).docx : Original project brief (copied)

How to deploy (quick steps):
1. Open the relevant notebook(s) in Google Colab and run cells (upload dataset to Colab or mount Google Drive).
2. To run Streamlit locally:
   - Install dependencies: `pip install -r requirements.txt`
   - Run: `streamlit run streamlit_app/streamlit_app.py`
3. If you trained models, place saved weights in `streamlit_app/models/` (create that folder) and the app will load them.

Notes:
- Notebooks contain clear instructions and cell markers.
- YOLOv8 section requires Ultralytics YOLOv8 (see YOLOv8 notebook).


## Deploying to Streamlit Community Cloud
1. Create a new GitHub repository and push the contents of this ZIP to it.
2. On https://streamlit.io/cloud, click 'New app', connect your GitHub repo, choose the branch and the file `streamlit_app.py` (at repo root), and deploy.
3. Make sure `requirements.txt` is present (included). If you have a GPU-trained model, upload only the `best_model.h5` file into `models/`.
