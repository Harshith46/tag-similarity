from tag_processor import clear_database, reinitialize_db

if __name__ == "__main__":
    try:
        print("Clearing database...")
        clear_database()
        print("Database cleared successfully!")
        
        print("\nReinitializing database connection...")
        reinitialize_db()
        print("Database connection reinitialized!")
        
    except Exception as e:
        print(f"Error: {str(e)}") 