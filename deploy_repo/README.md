# Privacy Policy Classifier (Vercel Deployment)

This repository contains a FastAPI backend and an HTML frontend for predicting privacy policy clause categories. 
This fulfills the bonus requirements for the **CSE440 Lab Project**.

## How to Deploy to Vercel

1. **Push to GitHub**:
   - Create a new GitHub repository.
   - Run the following commands in the `deploy_repo` folder:
     ```bash
     git init
     git add .
     git commit -m "Initial commit"
     git branch -M main
     git remote add origin https://github.com/YourUsername/YourRepoName.git
     git push -u origin main
     ```

2. **Deploy via Vercel**:
   - Go to [Vercel](https://vercel.com) and log in with your GitHub account.
   - Click **Add New Project** and import the repository you just created.
   - Vercel will automatically detect the Python backend (FastAPI) and deploy it using Serverless Functions based on `vercel.json`.
   - Once deployed, click the generated URL to view your beautiful UI and test predictions!

## Integration Details
- To use your actual trained model, place your `model.pkl` and `tfidf.pkl` (or NN files) inside the `api` folder and modify `api/index.py` to load them using `joblib` or `pickle`.
