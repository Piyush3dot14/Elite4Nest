from src.utils.logger import get_logger

logger = get_logger("Elite4Nest")

def run():
    logger.info("Elite4Nest pipeline started")
    logger.info("Loading data, encoding trials, clustering, predicting outcomes")

if __name__ == "__main__":
    run()
