try:
	from .a2c_acktr import A2C_ACKTR
except ImportError:
	A2C_ACKTR = None

try:
	from .ppo import PPO
except ImportError:
	PPO = None

from .macro_ppo import MacroPPO