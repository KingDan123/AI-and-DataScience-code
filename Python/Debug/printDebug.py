class BankAccount:
    def __init__(self, owner, balance):
        self.owner = owner
        self.balance = balance

    def withdraw(self, amount):
        # TEMPORARY DEBUG PRINT: Check values before operation
        print(f"[DEBUG] Before Withdrawal - Balance: {self.balance}, Request: {amount}")
        
        if amount <= self.balance:
            self.balance -= amount
        else:
            print("[DEBUG] Triggered: Insufficient funds branch")
            
        # TEMPORARY DEBUG PRINT: Check value after operation
        print(f"[DEBUG] After Withdrawal - Balance: {self.balance}")

# Test implementation
acc = BankAccount("Abebe", 500)
acc.withdraw(600)
