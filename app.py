import os
import gradio as gr
import anthropic

# Initialize Anthropic client
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# Stock symbols tool
def get_stock_symbols() -> list[str]:
    """Getting a list of popular tech stock symbols"""
    return [
        "AAPL",
        "GOOGL",
        "MSFT",
        "TSLA",
        "NVDA"
    ]

# Define tools in Claude's format
tools = [
    {
        "name": "get_stock_symbols",
        "description": "Getting a list of popular tech stock symbols",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
]

def process_tool_call(tool_name: str, tool_input: dict):
    """Process tool calls and return results"""
    if tool_name == "get_stock_symbols":
        return get_stock_symbols()
    return None

system_prompt = (
    "You are an expert stock market analyst. Help users make informed investment "
    "decisions by analyzing stocks and market trends. Use the get_stock_symbols tool "
    "to see available tech stocks."
)

def chat_with_agent(user_message: str, chat_history: list) -> tuple[list, str]:
    """Chat with the stock market expert agent"""
    
    # Add user message to chat history
    chat_history.append(("User", user_message))
    
    # Build messages for API
    messages = [
        {"role": "user", "content": user_message}
    ]
    
    # Get response from Claude
    response = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        system=system_prompt,
        tools=tools,
        messages=messages
    )
    
    # Process tool calls if the model requested them
    while response.stop_reason == "tool_use":
        tool_use_block = next(
            (block for block in response.content if block.type == "tool_use"),
            None
        )
        
        if tool_use_block:
            tool_result = process_tool_call(tool_use_block.name, tool_use_block.input)
            
            # Add assistant response and tool result to messages
            messages.append({"role": "assistant", "content": response.content})
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_block.id,
                        "content": str(tool_result)
                    }
                ]
            })
            
            # Get next response
            response = client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=1024,
                system=system_prompt,
                tools=tools,
                messages=messages
            )
    
    # Extract final text response
    final_response = ""
    for block in response.content:
        if hasattr(block, "text"):
            final_response += block.text
    
    # Add assistant response to chat history
    chat_history.append(("Assistant", final_response))
    
    return chat_history, ""

# Create Gradio interface
with gr.Blocks(title="Stock Market Expert Agent") as demo:
    gr.Markdown("# Stock Market Expert Agent")
    gr.Markdown("Chat with an AI stock market analyst powered by Claude")
    
    chatbot = gr.Chatbot(label="Conversation", height=500)
    
    with gr.Row():
        msg = gr.Textbox(
            label="Ask a question",
            placeholder="e.g., Which tech stocks should I buy for long-term growth?",
            scale=4
        )
        submit_btn = gr.Button("Send", scale=1)
    
    submit_btn.click(
        chat_with_agent,
        inputs=[msg, chatbot],
        outputs=[chatbot, msg]
    )
    
    msg.submit(
        chat_with_agent,
        inputs=[msg, chatbot],
        outputs=[chatbot, msg]
    )

if __name__ == "__main__":
    demo.launch(share=False)
