"""
Interactive Hangman Demo with HMM+RL
Shows the model playing Hangman step-by-step with predictions.
"""

import time
import random
from final_hmm_rl import HighAccuracyHMM, QLearningAgent
from hangman_env import HangmanEnvironment

# ===== Terminal UI Helpers (colors, banners, sections) =====
class UI:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    # Colors
    FG = {
        'gray': "\033[90m",
        'red': "\033[91m",
        'green': "\033[92m",
        'yellow': "\033[93m",
        'blue': "\033[94m",
        'magenta': "\033[95m",
        'cyan': "\033[96m",
        'white': "\033[97m",
    }

    # Symbols
    SYM = {
        'ok': '✅',
        'err': '❌',
        'info': '📎',
        'star': '✨',
        'play': '🎲',
        'gear': '⚙️',
        'bolt': '⚡',
        'chart': '📈',
        'hourglass': '⏳',
        'crystal': '🔮',
        'heart': '❤️',
    }

def color(text, c=None, bold=False, dim=False):
    prefix = ''
    if bold:
        prefix += UI.BOLD
    if dim:
        prefix += UI.DIM
    if c:
        prefix += UI.FG.get(c, '')
    return f"{prefix}{text}{UI.RESET}"

def banner(title, subtitle=None):
    line = "━" * 70
    print("\n" + color(line, 'blue', bold=True))
    print(color(f" {title}", 'blue', bold=True))
    print(color(line, 'blue', bold=True))
    if subtitle:
        print(color(subtitle, 'gray'))
        print(color(line, 'blue', bold=True) + "\n")

def section(title):
    edge = color("┏" + "━" * 68 + "┓", 'magenta', bold=True)
    print("\n" + edge)
    print(color(f"┃ {title}", 'magenta', bold=True))
    print(color("┗" + "━" * 68 + "┛", 'magenta', bold=True))

def stat(label, value, value_color='white'):
    print(f"   {color(label+':', 'gray', dim=True):<22} {color(value, value_color, bold=True)}")

def lives_hearts(n):
    if n <= 0:
        return color('💔' * 1, 'red', bold=True)
    return color(UI.SYM['heart'] + ' ', 'red') * n

def progress_bar(current, total, width=24, good_color='green', bad_color='red'):
    if total <= 0:
        return ''
    ratio = max(0.0, min(1.0, current / total))
    filled = int(ratio * width)
    bar = '█' * filled + '░' * (width - filled)
    col = good_color if ratio >= 0.5 else bad_color
    return color(bar, col, bold=True) + f" {int(ratio*100)}%"

def print_header():
    """Print demo header with improved styling."""
    banner(
        "🎯 HANGMAN AI DEMO - HMM + RL in Action",
        "Watching the model play Hangman with high training accuracy"
    )

def print_game_state(word, masked_word, guessed_letters, lives_left, hmm_probs, action=None, q_value=None):
    """Print current game state with colors and structured layout."""
    section("📝 Current State")

    stat("Pattern", color(masked_word.replace('_', color('_', 'gray', dim=True)), 'white', bold=True))
    stat("Word Length", f"{len(word)} letters", 'cyan')
    guessed_str = ', '.join(sorted(guessed_letters)) if guessed_letters else 'None'
    stat("Guessed Letters", guessed_str, 'yellow')
    stat("Lives Remaining", lives_hearts(lives_left))

    revealed = sum(1 for c in masked_word if c != '_')
    prog = progress_bar(revealed, len(word))
    stat("Progress", prog)

    if hmm_probs:
        section(f"{UI.SYM['crystal']} HMM Top Predictions")
        sorted_probs = sorted(hmm_probs.items(), key=lambda x: x[1], reverse=True)[:5]
        for i, (letter, prob) in enumerate(sorted_probs, 1):
            bar = progress_bar(prob, 1.0, width=20, good_color='cyan', bad_color='cyan')
            print(f"      {color(str(i)+'.', 'gray', dim=True)} {color(letter.upper(), 'cyan', bold=True)}  {bar}")

    if action:
        section("🤖 Decision")
        if q_value is not None:
            hmm_prob = hmm_probs.get(action, 0) if hmm_probs else 0
            combined = q_value + (hmm_prob * 50)
            stat("Q-value", f"{q_value:.3f}", 'yellow')
            stat("HMM × 50", f"{hmm_prob*50:.3f}", 'cyan')
            stat("Combined", f"{combined:.3f}", 'green')
        print(f"\n   {UI.SYM['star']} MODEL GUESSES: {color(action.upper(), 'green', bold=True)}")

def demo_game(word, hmm, agent, delay=2):
    """Play a single game with demo output."""
    env = HangmanEnvironment(max_wrong_guesses=6)
    state = env.reset(word)
    masked_word, guessed_letters, lives_left, done, info = state
    
    section(f"{UI.SYM['play']} New Game")
    print(f"   Target Word: {color('*' * len(word), 'gray')} (hidden)")
    print(f"   {color('You\'ll see it revealed as the game progresses...', 'gray', dim=True)}")
    
    turn = 0
    
    while not done and turn < 26:
        turn += 1
        section(f"Turn {turn}")
        
        # Get HMM predictions
        hmm_probs = hmm.get_probabilities(masked_word, guessed_letters)
        
        # Get Q-value for top HMM prediction
        state_key = agent.state_key(masked_word, guessed_letters, lives_left)
        if state_key in agent.Q:
            available = [c for c in 'abcdefghijklmnopqrstuvwxyz' if c not in guessed_letters]
            if hmm_probs:
                top_hmm_letter = max(hmm_probs.items(), key=lambda x: x[1])[0]
                if top_hmm_letter in available:
                    q_val = agent.Q[state_key].get(top_hmm_letter, 0.0)
                else:
                    q_val = 0.0
            else:
                q_val = 0.0
        else:
            q_val = 0.0
        
        # Agent selects action
        action = agent.select_action(masked_word, guessed_letters, lives_left, hmm_probs, training=False)
        
        # Print game state
        print_game_state(word, masked_word, guessed_letters, lives_left, hmm_probs, action, q_val)
        
        # Wait before showing result
        print(f"\n   {UI.SYM['hourglass']} Processing...")
        time.sleep(delay)
        
        # Execute action
        new_state = env.step(action)
        new_masked, new_guessed, new_lives, new_done, reward, new_info = new_state
        
        # Show result
        section("📊 Result")
        if action in word:
            print(f"      {UI.SYM['ok']} {color('CORRECT!', 'green', bold=True)} '{color(action.upper(), 'green', bold=True)}' is in the word!")
            print(f"      New Pattern: {color(new_masked, 'green', bold=True)}")
        else:
            print(f"      {UI.SYM['err']} {color('WRONG!', 'red', bold=True)} '{color(action.upper(), 'red', bold=True)}' is not in the word.")
            print(f"      Lives lost. Remaining: {lives_hearts(new_lives)}")
        
        # Update state
        masked_word, guessed_letters, lives_left, done = new_masked, new_guessed, new_lives, new_done
        
        if done:
            print()
            if new_info['won']:
                section("🎉 Game Won")
                stat("Word", word.upper(), 'green')
                stat("Turns taken", str(turn), 'cyan')
                stat("Wrong guesses", str(new_info['wrong_guesses']), 'yellow')
                stat("Final Score", f"{reward:.1f} points", 'green')
            else:
                section("💀 Game Lost")
                stat("Word", word.upper(), 'red')
                stat("Wrong guesses", str(new_info['wrong_guesses']), 'red')
                stat("Final Score", f"{reward:.1f} points", 'red')
    
    return new_info['won'], new_info['wrong_guesses'], turn


def main():
    """Main demo function."""
    print_header()
    
    # Load models
    print(color("📦 Loading models...", 'blue', bold=True))
    try:
        hmm = HighAccuracyHMM()
        hmm.load('models/hmm_model.pkl')
        print(f"   {UI.SYM['ok']} HMM loaded")
        
        agent = QLearningAgent.load('models/rl_agent.pkl')
        agent.epsilon = 0  # No exploration for demo
        print(f"   {UI.SYM['ok']} RL Agent loaded")
    except Exception as e:
        print(f"   {UI.SYM['err']} {color('Error loading models:', 'red', bold=True)} {e}")
        print(color("   Please train models first by running: python final_hmm_rl.py", 'gray'))
        return
    
    # Load training words from corpus.txt (where we have 95% accuracy)
    print(color("\n📚 Loading random words from corpus.txt...", 'blue', bold=True))
    try:
        with open('corpus.txt', 'r') as f:
            all_words = [line.strip().lower() for line in f if line.strip()]
        print(f"   {UI.SYM['ok']} Loaded {len(all_words)} words from corpus.txt")
        
        # Shuffle for true randomness
        random.shuffle(all_words)
        train_words = all_words  # Use all words for demo
    except FileNotFoundError:
        print(f"   {UI.SYM['err']} {color('Error: corpus.txt not found!', 'red', bold=True)}")
        print(color("   Please make sure corpus.txt is in the current directory.", 'gray'))
        return
    except Exception as e:
        print(f"   {UI.SYM['err']} Error loading corpus: {e}")
        return
    
    banner("🎮 DEMO MODE", "Playing with 2-second delays to show HMM+RL decisions")
    print(color("Press Ctrl+C to stop at any time", 'gray'))
    
    # Demo stats
    games_won = 0
    games_played = 0
    total_wrong = 0
    
    try:
        while True:
            # Pick random word from training set
            word = random.choice(train_words)
            games_played += 1
            
            section(f"GAME #{games_played}")
            
            # Play game
            won, wrong, turns = demo_game(word, hmm, agent, delay=2)
            
            if won:
                games_won += 1
            total_wrong += wrong
            
            # Stats
            success_rate = games_won / games_played
            avg_wrong = total_wrong / games_played
            
            section(f"{UI.SYM['chart']} Overall Stats (so far)")
            stat("Games Played", str(games_played), 'cyan')
            stat("Games Won", str(games_won), 'green')
            stat("Success Rate", f"{success_rate:.1%}", 'green' if success_rate >= 0.7 else 'yellow')
            stat("Avg Wrong Guesses", f"{avg_wrong:.2f}", 'yellow' if avg_wrong <= 3 else 'red')
            
            print(f"\n{UI.SYM['hourglass']} Waiting 3 seconds before next game...")
            print(color("   (Press Ctrl+C to stop)", 'gray', dim=True))
            time.sleep(3)
            
    except KeyboardInterrupt:
        banner("🛑 DEMO STOPPED BY USER")
        if games_played > 0:
            success_rate = games_won / games_played
            avg_wrong = total_wrong / games_played
            section("📊 Final Statistics")
            stat("Total Games", str(games_played), 'cyan')
            stat("Games Won", str(games_won), 'green')
            stat("Success Rate", f"{success_rate:.1%}", 'green' if success_rate >= 0.7 else 'yellow')
            stat("Avg Wrong Guesses", f"{avg_wrong:.2f}", 'yellow' if avg_wrong <= 3 else 'red')
        else:
            section("📊 No games completed yet")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'single':
        # Single game demo
        print_header()
        
        # Load models
        print("📦 Loading models...")
        hmm = HighAccuracyHMM()
        hmm.load('models/hmm_model.pkl')
        agent = QLearningAgent.load('models/rl_agent.pkl')
        agent.epsilon = 0
        
        # Pick a word or use provided
        if len(sys.argv) > 2:
            word = sys.argv[2].lower()
            print(f"   Using provided word: {color(word.upper(), 'cyan', bold=True)}")
        else:
            print(f"   Picking random word from corpus.txt...")
            with open('corpus.txt', 'r') as f:
                all_words = [line.strip().lower() for line in f if line.strip()]
            word = random.choice(all_words)
            print(f"   {UI.SYM['ok']} Random word selected from {len(all_words)} words in corpus.txt")
        
        print(f"\n🎲 Playing single game with word: {color(word.upper(), 'green', bold=True)}")
        demo_game(word, hmm, agent, delay=2)
    else:
        # Continuous demo
        main()

