# Neural Networks Simulations

Interactive Streamlit app for visualizing and experimenting with neural network concepts.

## Local run

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Start the app:

   ```bash
   streamlit run streamlit_app.py
   ```

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Go to https://share.streamlit.io and sign in.
3. Click New app.
4. Choose:
   - Repository: your GitHub repo
   - Branch: main
   - Main file path: streamlit_app.py
5. Click Deploy.

Streamlit will install packages from requirements.txt and run streamlit_app.py automatically.

## Notes

- Python version for deployment is pinned in runtime.txt.
- If deployment fails, check the app logs in Streamlit Cloud for missing dependencies or runtime errors.
