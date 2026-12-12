import cProfile
import time

def pour_juice():
    # This task is fast
    time.sleep(0.05)

def toast_bread():
    # This task is slow! It simulates a bottleneck
    time.sleep(3.0)

def make_breakfast():
    pour_juice()
    toast_bread()

# Start the profile stopwatch on our breakfast function
cProfile.run('make_breakfast()')
