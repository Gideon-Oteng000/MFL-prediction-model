# NFL Prediction Model

A machine learning-based NFL game prediction system using Python, PostgreSQL, and various data science libraries.

## Setup Instructions

### 1. Environment Setup

Activate your virtual environment:
```bash
source .venv/Scripts/activate
```

### 2. Database Configuration

1. Edit the `.env` file with your PostgreSQL credentials:
```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=nfl_predictions
DB_USER=postgres
DB_PASSWORD=your_password_here
```

2. Make sure PostgreSQL is running on your system.

### 3. Initialize Database

Run the initialization script to create the database and tables:
```bash
python init_db.py
```

This will:
- Create the `nfl_predictions` database
- Create all necessary tables (teams, games, team_stats, predictions, model_performance)

## Database Schema

### Tables Created:

- **teams**: NFL team information
- **games**: Game schedules and results
- **team_stats**: Team statistics by season/week
- **predictions**: Model predictions for games
- **model_performance**: Model accuracy and performance metrics

## Project Structure

```
NFL Prediction Model/
├── .venv/                  # Virtual environment
├── src/
│   ├── database/          # Database connection and config
│   ├── models/            # SQLAlchemy models
│   ├── api/               # FastAPI endpoints (future)
│   ├── tasks/             # Data collection tasks (future)
│   └── utils/             # Utility functions (future)
├── .env                   # Environment variables (DO NOT commit)
├── .env.example          # Example environment file
├── init_db.py            # Database initialization script
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## Next Steps

1. Verify database connection
2. Create data collection scripts using nfl-data-py
3. Build feature engineering pipeline
4. Train prediction models
5. Set up API endpoints with FastAPI
6. Implement automated predictions with Celery
