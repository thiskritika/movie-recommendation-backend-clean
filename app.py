
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import json
import requests
import re
from pymongo import MongoClient
from bson import ObjectId
from typing import List

# MongoDB setup
client = MongoClient("mongodb://localhost:27017/")
db = client["movie_recommendations"]
recommendations_collection = db["recommendations"]

# Pydantic models
class RecommendationRequest(BaseModel):
    user_input: str

class RecommendationResponse(BaseModel):
    id: str
    user_input: str
    recommended_movies: List[str]
    timestamp: str

    class Config:
        json_encoders = {
            ObjectId: str
        }

# FastAPI app
app = FastAPI(title="Movie Recommendation API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_huggingface_recommendations(user_input: str) -> list:
    """Get movie recommendations using Hugging Face API"""
    
    API_URL = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium"
    headers = {"Authorization": "Bearer {HF_API_KEY}"}
    
    prompt = f"""
    Based on this movie preference: "{user_input}"
    Recommend exactly 5 movies in this format:
    1. Movie Title (Year)
    2. Movie Title (Year)
    3. Movie Title (Year)
    4. Movie Title (Year)
    5. Movie Title (Year)
    
    Provide only the numbered list, nothing else.
    """
    
    try:
        response = requests.post(API_URL, headers=headers, json={"inputs": prompt})
        
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                generated_text = result[0].get('generated_text', '')
                return parse_movie_list(generated_text)
        
        # Fallback to our enhanced mock data
        return get_enhanced_mock_recommendations(user_input)
        
    except Exception as e:
        print(f"Hugging Face API error: {e}")
        return get_enhanced_mock_recommendations(user_input)

def parse_movie_list(text: str) -> list:
    """Parse movie list from AI response"""
    movies = []
    lines = text.split('\n')
    
    for line in lines:
        # Match patterns like "1. Movie Title (Year)" or "- Movie Title (Year)"
        match = re.search(r'(\d+\.\s*|-\s*)(.+?)\s*\((\d{4})\)', line)
        if match:
            movie_title = match.group(2).strip()
            year = match.group(3)
            movies.append(f"{movie_title} ({year})")
    
    return movies if movies else get_enhanced_mock_recommendations("popular movies")

# Enhanced mock data with more movies
ENHANCED_MOVIE_DATABASE = {
    "action": [
        "The Dark Knight (2008)", "Mad Max: Fury Road (2015)", "John Wick (2014)",
        "Die Hard (1988)", "The Matrix (1999)", "Mission: Impossible - Fallout (2018)",
        "Avengers: Endgame (2019)", "The Bourne Identity (2002)", "Gladiator (2000)",
        "Kill Bill: Vol. 1 (2003)", "Black Panther (2018)", "Captain America: Winter Soldier (2014)"
    ],
    "comedy": [
        "Superbad (2007)", "The Hangover (2009)", "Bridesmaids (2011)", 
        "Step Brothers (2008)", "Anchorman: The Legend of Ron Burgundy (2004)",
        "Airplane! (1980)", "The Grand Budapest Hotel (2014)", "Groundhog Day (1993)",
        "Mean Girls (2004)", "21 Jump Street (2012)", "Deadpool (2016)", "The Big Lebowski (1998)"
    ],
    "drama": [
        "The Shawshank Redemption (1994)", "Forrest Gump (1994)", "The Godfather (1972)",
        "Pulp Fiction (1994)", "Fight Club (1999)", "Goodfellas (1990)",
        "The Social Network (2010)", "Parasite (2019)", "The Green Mile (1999)",
        "Schindler's List (1993)", "The Godfather Part II (1974)", "12 Years a Slave (2013)"
    ],
    "sci-fi": [
        "Inception (2010)", "Interstellar (2014)", "Blade Runner 2049 (2017)",
        "The Matrix (1999)", "Star Wars: The Empire Strikes Back (1980)",
        "Arrival (2016)", "The Martian (2015)", "Ex Machina (2014)",
        "District 9 (2009)", "Back to the Future (1985)", "Dune (2021)", "The Fifth Element (1997)"
    ],
    "romance": [
        "The Notebook (2004)", "La La Land (2016)", "Pride and Prejudice (2005)",
        "Before Sunrise (1995)", "Eternal Sunshine of the Spotless Mind (2004)",
        "Crazy Rich Asians (2018)", "When Harry Met Sally (1989)", 
        "Silver Linings Playbook (2012)", "A Star is Born (2018)", 
        "The Princess Bride (1987)", "Titanic (1997)", "Romeo + Juliet (1996)"
    ],
    "horror": [
        "Get Out (2017)", "The Shining (1980)", "Hereditary (2018)",
        "A Quiet Place (2018)", "The Conjuring (2013)", "It (2017)",
        "The Exorcist (1973)", "Psycho (1960)", "Alien (1979)"
    ],
    "thriller": [
        "Se7en (1995)", "Gone Girl (2014)", "Shutter Island (2010)",
        "Prisoners (2013)", "The Silence of the Lambs (1991)", "Zodiac (2007)"
    ],
    "animation": [
        "Spirited Away (2001)", "The Lion King (1994)", "Toy Story (1995)",
        "Spider-Man: Into the Spider-Verse (2018)", "Your Name (2016)"
    ]
}

def get_enhanced_mock_recommendations(user_input: str) -> list:
    """Enhanced mock recommendations with better matching"""
    import random
    
    user_lower = user_input.lower()
    
    # Keyword to genre mapping
    keyword_mapping = {
        'action': ['action', 'fight', 'battle', 'adventure', 'explosion', 'martial arts', 'superhero'],
        'comedy': ['comedy', 'funny', 'humor', 'laugh', 'hilarious'],
        'drama': ['drama', 'emotional', 'serious', 'life story', 'biography'],
        'sci-fi': ['sci-fi', 'science fiction', 'space', 'future', 'alien', 'robot', 'ai'],
        'romance': ['romance', 'love', 'romantic', 'relationship', 'couple'],
        'horror': ['horror', 'scary', 'terror', 'frightening', 'ghost'],
        'thriller': ['thriller', 'suspense', 'mystery', 'crime'],
        'animation': ['animation', 'animated', 'cartoon', 'anime']
    }
    
    # Find matching genres
    matched_genres = []
    for genre, keywords in keyword_mapping.items():
        if any(keyword in user_lower for keyword in keywords):
            matched_genres.append(genre)
    
    # If no match, use popular mix
    if not matched_genres:
        matched_genres = ['action', 'drama', 'comedy']
    
    # Select movies
    recommendations = []
    for genre in matched_genres[:2]:
        if genre in ENHANCED_MOVIE_DATABASE:
            movies = ENHANCED_MOVIE_DATABASE[genre]
            recommendations.extend(random.sample(movies, min(3, len(movies))))
    
    # Ensure 5 recommendations
    if len(recommendations) < 5:
        all_movies = []
        for genre_movies in ENHANCED_MOVIE_DATABASE.values():
            all_movies.extend(genre_movies)
        additional = random.sample(all_movies, 5 - len(recommendations))
        recommendations.extend(additional)
    
    return random.sample(recommendations, min(5, len(recommendations)))

@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendation(request: RecommendationRequest):
    try:
        # Choose your preferred method:
        # Option 1: Hugging Face API
        # movies = get_huggingface_recommendations(request.user_input)
        
        # Option 2: Enhanced mock data (no API needed)
        movies = get_enhanced_mock_recommendations(request.user_input)
        
        # Save to MongoDB
        recommendation_data = {
            "user_input": request.user_input,
            "recommended_movies": movies,
            "timestamp": datetime.utcnow()
        }
        
        result = recommendations_collection.insert_one(recommendation_data)
        
        return RecommendationResponse(
            id=str(result.inserted_id),
            user_input=request.user_input,
            recommended_movies=movies,
            timestamp=recommendation_data["timestamp"].isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/recommendations", response_model=List[RecommendationResponse])
async def get_all_recommendations():
    try:
        recommendations = list(recommendations_collection.find().sort("timestamp", -1))
        
        response_list = []
        for rec in recommendations:
            response_list.append(
                RecommendationResponse(
                    id=str(rec["_id"]),
                    user_input=rec["user_input"],
                    recommended_movies=rec["recommended_movies"],
                    timestamp=rec["timestamp"].isoformat()
                )
            )
        
        return response_list
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/recommendations/{recommendation_id}", response_model=RecommendationResponse)
async def get_recommendation_by_id(recommendation_id: str):
    try:
        rec = recommendations_collection.find_one({"_id": ObjectId(recommendation_id)})
        if not rec:
            raise HTTPException(status_code=404, detail="Recommendation not found")
        
        return RecommendationResponse(
            id=str(rec["_id"]),
            user_input=rec["user_input"],
            recommended_movies=rec["recommended_movies"],
            timestamp=rec["timestamp"].isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/recommendations/{recommendation_id}")
async def delete_recommendation(recommendation_id: str):
    try:
        result = recommendations_collection.delete_one({"_id": ObjectId(recommendation_id)})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Recommendation not found")
        
        return {"message": "Recommendation deleted successfully"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/movies/genres")
async def get_available_genres():
    """Get list of all available genres"""
    return list(ENHANCED_MOVIE_DATABASE.keys())

@app.get("/movies/genre/{genre_name}")
async def get_movies_by_genre(genre_name: str):
    """Get all movies in a specific genre"""
    movies = ENHANCED_MOVIE_DATABASE.get(genre_name.lower())
    if not movies:
        raise HTTPException(status_code=404, detail=f"Genre '{genre_name}' not found")
    return {"genre": genre_name, "movies": movies}

@app.get("/")
async def root():
    return {"message": "Movie Recommendation API is running with MongoDB!"}

@app.get("/health")
async def health_check():
    try:
        # Test MongoDB connection
        client.admin.command('ping')
        return {
            "status": "healthy", 
            "database": "connected",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {
            "status": "unhealthy", 
            "database": "disconnected",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)