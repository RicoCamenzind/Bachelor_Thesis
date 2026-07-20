import pandas as pd
from datetime import timedelta
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load your data
surveys = pd.read_csv('surveys.csv')  # columns: survey_id, title, launch_date
projects = pd.read_csv('projects.csv')  # columns: project_id, title, release_date

# Initialize embedding model (lightweight option)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Generate embeddings
survey_embeddings = model.encode(surveys['title'].tolist())
project_embeddings = model.encode(projects['title'].tolist())

# Compute cosine similarity matrix
similarity_matrix = cosine_similarity(survey_embeddings, project_embeddings)

def match_surveys_to_projects(surveys_df, projects_df, sim_matrix, max_date_gap_months=6):
    """
    Match surveys to projects using semantic similarity + temporal constraint.
    Returns matched pairs with confidence scores.
    """
    matches = []
    
    for survey_idx, survey_row in surveys_df.iterrows():
        survey_date = pd.to_datetime(survey_row['launch_date'])
        
        # Find all projects that came AFTER this survey (temporal constraint)
        valid_project_indices = []
        for proj_idx, proj_row in projects_df.iterrows():
            proj_date = pd.to_datetime(proj_row['release_date'])
            
            # HARD FILTER: Project must be published after survey launch
            if proj_date >= survey_date:
                # Optional: Add upper bound to avoid matching with very old projects
                if proj_date <= survey_date + timedelta(days=max_date_gap_months * 30):
                    valid_project_indices.append(proj_idx)
        
        if not valid_project_indices:
            continue
        
        # Get similarities for valid candidates
        valid_similarities = sim_matrix[survey_idx, valid_project_indices]
        
        if len(valid_similarities) > 0:
            best_proj_idx = valid_project_indices[np.argmax(valid_similarities)]
            best_score = np.max(valid_similarities)
            
            # Calculate date gap as additional signal
            proj_date = pd.to_datetime(projects_df.iloc[best_proj_idx]['release_date'])
            date_gap_days = (proj_date - survey_date).days
            
            # Composite score: similarity weighted + date penalty
            # Closer dates = slightly higher score
            date_bonus = max(0, 1 - (date_gap_days / (max_date_gap_months * 30)))
            composite_score = (0.7 * best_score) + (0.3 * date_bonus)
            
            matches.append({
                'survey_id': survey_row['survey_id'],
                'survey_title': survey_row['title'],
                'survey_date': survey_date,
                'project_id': projects_df.iloc[best_proj_idx]['project_id'],
                'project_title': projects_df.iloc[best_proj_idx]['title'],
                'project_date': proj_date,
                'similarity_score': best_score,
                'date_gap_days': date_gap_days,
                'composite_score': composite_score
            })
    
    return pd.DataFrame(matches)

# Run matching
matches = match_surveys_to_projects(surveys, projects, similarity_matrix)

# Filter by minimum confidence threshold
high_confidence_matches = matches[matches['composite_score'] >= 0.6]

print(f"Total possible matches: {len(matches)}")
print(f"High confidence matches (score >= 0.6): {len(high_confidence_matches)}")