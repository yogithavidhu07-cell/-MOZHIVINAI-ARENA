
import streamlit as st
import time

from intent_parser import parse_voice_command
from game_controller import process_commands


st.set_page_config(
    page_title="MOZHIVINAI ARENA",
    page_icon="🎮",
    layout="wide"
)

st.title("🎮 MOZHIVINAI ARENA")
st.subheader("Offline Voice-Controlled Gaming Assistant")

st.info(
    "Simulation Dashboard | Voice and vision modules "
    "will be connected after integration."
)

# Sidebar
st.sidebar.header("System Status")
st.sidebar.success("Decision Engine: Loaded")
st.sidebar.success("Intent Parser: Loaded")
st.sidebar.warning("Voice Engine: Awaiting integration")
st.sidebar.warning("Game Vision: Awaiting integration")

# Main input
st.header("Voice Command Input")

voice_input = st.text_input(
    "Enter a command",
    placeholder="Play Valkyrie at middle then Fireball at right bridge"
)

st.header("Game State (Simulation)")

col1, col2 = st.columns(2)

with col1:
    hand = st.multiselect(
        "Detected cards",
        [
            "valkyrie", "fireball", "knight", "arrows",
            "archers", "giant", "goblin", "musketeer",
            "mini pekka", "wizard", "witch", "pekka",
            "hog rider", "skeleton army", "zap", "baby dragon"
        ],
        default=["valkyrie", "fireball", "knight", "arrows"]
    )

with col2:
    elixir = st.slider(
        "Available elixir",
        min_value=0,
        max_value=10,
        value=7
    )

if st.button("Process Command", type="primary"):

    if not voice_input.strip():
        st.error("Please enter a command.")

    elif len(hand) != 4:
        st.error("Select exactly four cards for the test game state.")

    else:
        start_time = time.time()

        # Build simulated game state
        game_state = {
            "hand": hand,
            "elixir": elixir,
            "timestamp": time.time(),
            "hand_confidence": 0.95,
            "elixir_confidence": 0.95
        }

        # Parse command
        parsed_data = parse_voice_command(voice_input)

        if parsed_data["error"]:
            st.error(parsed_data["error"])

        else:
            # Validate commands
            output = process_commands(
                parsed_data,
                game_state
            )

            processing_time = (
                time.time() - start_time
            ) * 1000

            st.divider()
            st.header("Command Results")

            for item in output["results"]:

                command = item["command"]
                result = item["validation"]

                with st.container(border=True):

                    st.write(
                        f"**Card:** {command['card'].title()}"
                    )

                    st.write(
                        f"**Arena Position:** {command['position'].title()}"
                    )

                    if result["approved"]:
                        st.success("APPROVED - SIMULATION")
                    else:
                        st.error("REJECTED")

                    st.write(
                        f"**Reason:** {result['reason']}"
                    )

                    if result["approved"]:
                        st.write(
                            f"**Required Elixir:** "
                            f"{result['required_elixir']}"
                        )

            st.divider()

            a, b, c = st.columns(3)

            a.metric("Commands", len(output["results"]))

            approved = sum(
                1 for item in output["results"]
                if item["validation"]["approved"]
            )

            b.metric("Approved", approved)

            c.metric(
                "Processing Time",
                f"{processing_time:.2f} ms"
            )

            st.caption(
                "All results are simulated. No real game action is executed."
            )

st.divider()

st.caption("MOZHIVINAI ARENA | Module 2 Integration")
