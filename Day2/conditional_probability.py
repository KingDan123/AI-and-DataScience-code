def calculate_football_win_probability():
    # Hypothetical historical data (Total 100 matches)
    total_matches = 100
    wins = 60
    striker_played = 40
    
    # Matches where the team won AND the striker played
    wins_with_striker = 35
    
    # 1. Probability of Winning
    p_win = wins / total_matches
    print(f"Probability of Winning: {p_win:.2%}")   
    
    # 2. Probability Striker plays
    p_striker = striker_played / total_matches
    print(f"Probability Striker Plays: {p_striker:.2%}")
    
    # 3. Conditional Probability: P(Win | Striker)
    # Formula: P(Win AND Striker) / P(Striker)
    p_win_given_striker = wins_with_striker / striker_played
    
    #4. without striker: P(Win | No Striker)
    wins_without_striker = wins - wins_with_striker
    p_win_given_no_striker = wins_without_striker / (total_matches - striker_played)
    return p_win_given_striker, p_win_given_no_striker

win_prob, no_striker_prob = calculate_football_win_probability()

#conditional probability of winning given the star striker is playing
print(f"Probability of winning, GIVEN the star striker is playing: {win_prob:.2%}")
print(f"Probability of winning, GIVEN the star striker is NOT playing: {no_striker_prob:.2%}")