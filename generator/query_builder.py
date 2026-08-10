import config


def build_master_query(history: list[dict], current_input: str) -> str:
    """
    Constructs the master query for retrieval on follow-up turns.
    Scans history in reverse to find the index of the last 'query' state message.
    Collects inputs from that anchor onwards, and appends the current_input.
    Joins all with " , ".
    If no 'query' state is found, falls back to returning just the current_input.
    """
    anchor_idx = -1
    for i in range(len(history) - 1, -1, -1):
        if history[i].get("agent_state") == "query":
            anchor_idx = i
            break
            
    if anchor_idx == -1:
        # Edge case: no prior query state
        return current_input
        
    inputs = []
    relevant = history[anchor_idx:][-config.MAX_HISTORY_MESSAGES:]
    for msg in relevant:
        if msg.get("agent_state") == "greeting":
            continue
        inp = msg.get("input", "").strip()
        if inp:
            inputs.append(inp)
        
    current = current_input.strip()
    if current:
        inputs.append(current)
    
    if not inputs:
        return current_input.strip()
    per_input = max(128, config.MAX_HISTORY_CHARS // len(inputs))
    return "\n".join(value[:per_input] for value in inputs)
