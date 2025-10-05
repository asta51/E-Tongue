from flask import Flask
from flask_sqlalchemy import SQLAlchemy
import os

# ----------------------------
# --- DATABASE CONFIGURATION ---
# ----------------------------
DB_USER = "asta"                  # MySQL username
DB_PASSWORD = "something"         # MySQL password
DB_HOST = "localhost"             # Hostname of the MySQL server
DB_NAME = "e_tongue_db"           # Database name

# SQLAlchemy Database URI format
DATABASE_URI = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}"

# ----------------------------
# --- FLASK APP SETUP -------
# ----------------------------
app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = DATABASE_URI
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

# Initialize SQLAlchemy
db = SQLAlchemy(app)

# ----------------------------
# --- DATABASE MODEL -------
# ----------------------------
class SensorReading(db.Model):
    __tablename__ = "sensor_readings"
    
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, server_default=db.func.now())
    avg_tds = db.Column(db.Float, nullable=False)
    peak_tds = db.Column(db.Float, nullable=False)
    std_tds = db.Column(db.Float, nullable=False)
    avg_mq135 = db.Column(db.Float, nullable=False)
    peak_mq135 = db.Column(db.Float, nullable=False)
    std_mq135 = db.Column(db.Float, nullable=False)
    predicted_label = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    
    # --- THIS IS THE MISSING COLUMN ---
    probabilities = db.Column(db.JSON)

    def __repr__(self):
        return f"<SensorReading {self.id} | {self.predicted_label} ({self.confidence})>"

# ----------------------------
# --- DATABASE INITIALIZATION --
# ----------------------------
def setup_database():
    """Creates the database and tables if they don't exist."""
    try:
        with app.app_context():
            print("[INFO] Initializing database...")
            # Drop the old table to ensure the new schema is applied
            print("[INFO] Dropping existing tables...")
            db.drop_all()
            # Create the new table with the updated schema
            print("[INFO] Creating new tables...")
            db.create_all()
            print("[SUCCESS] Database setup complete.")
    except Exception as e:
        print("[ERROR] Failed to setup database:", e)

# ----------------------------
# --- ENTRY POINT ----------
# ----------------------------
if __name__ == "__main__":
    setup_database()
