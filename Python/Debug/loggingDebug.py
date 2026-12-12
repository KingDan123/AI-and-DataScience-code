import logging

# Configure logging system to output to a file or stream with a timestamp
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def process_transaction(account_id, amount):
    logging.info(f"Initiating transaction check for Account: {account_id}")
    
    if amount < 0:
        logging.error(f"Transaction aborted: Negative amount detected ({amount})")
        return False
        
    logging.debug(f"Transaction successful for {account_id}. Amount: {amount}")
    return True

process_transaction("ACC-101", -50)
