"""Hand-written rows in the SWE-smith "tool" shape. Synthetic, not real dataset content."""

MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant.", "agent": "main",
     "message_type": "system_prompt"},
    {"role": "user", "content": [{"type": "text", "text": "Fix the bug."}], "agent": "main",
     "message_type": "observation"},
    {"role": "assistant", "content": "Looking.", "thought": "Looking.", "action": "ls",
     "agent": "main", "message_type": "action",
     "tool_calls": [{"id": "call_1", "type": "function",
                     "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]},
    {"role": "tool", "content": [{"type": "text", "text": "a.py"}], "agent": "main",
     "message_type": "observation", "tool_call_ids": ["call_1"]},
    {"role": "assistant", "content": "Done.", "agent": "main", "message_type": "action",
     "tool_calls": None},
]

ROW = {
    "traj_id": "demo__repo.abc.1234",
    "instance_id": "demo__repo.abc",
    "resolved": True,
    "model": "example-model",
    "patch": "",
}
