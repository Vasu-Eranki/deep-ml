import numpy as np

def apply_rope(x: np.ndarray, positions: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """
    Apply Rotary Positional Embeddings (RoPE) to input embeddings.
    
    Args:
        x: Input embeddings of shape (seq_len, d), d must be even
        positions: Position indices of shape (seq_len,)
        base: Base for frequency computation (default: 10000.0)
    
    Returns:
        Embeddings with rotary positional encoding applied, shape (seq_len, d)
    """
    # Your code here
    seq_len,d = x.shape 
    frequencies = 2*np.arange(0,d//2,1)/d
    frequencies = 1/base**frequencies
    frequencies = np.expand_dims(frequencies,0)
    positions = np.expand_dims(positions,1)
    theta = positions*frequencies
    even = x[:,::2]
    odd = x[:,1::2]
    out = np.zeros_like(x)
    out[:,::2] = np.cos(theta)*even - np.sin(theta)*odd
    out[:,1::2] = np.sin(theta)*even + np.cos(theta)*odd
    
    return out
