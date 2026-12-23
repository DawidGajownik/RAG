"""Application entry point."""
from src.main import main


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Program stopped by inpatient user.")
