import os
import torch
import yaml
from macro.policy_network.algo.ppo import PPO
from macro.policy_network.macro_model import MacroPolicy
from macro.net_env.cpn_env import CPNEnv
from macro.policy_network.storage import RolloutStorage

def train_on_labyrinth(arch_name, no_gat):
    os.environ['ABLATION_NO_GAT'] = str(no_gat)
    print(f"\n🚀 Training {arch_name} on Labyrinth_MEC_200 for 10,000 steps...")
    
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        train_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)
        
    class DummyArgs: pass
    args = DummyArgs()
    args.task_seed = 42
    args.benchmark_mode = 'none'
    args.auto_generate_compute = False
    
    from macro.net_env.cpn_env import TOPO_ALIASES
    TOPO_ALIASES['Labyrinth_MEC_200'] = 'Labyrinth_MEC_200'
    train_cfg['topology'] = 'Labyrinth_MEC_200'
    
    env = CPNEnv(args, task_cfg, train_cfg)
    env_meta = env.setup('Labyrinth_MEC_200')
    env_meta['task_feat_dim'] = 7
    
    model = MacroPolicy(env_meta)
    model.train()
    
    agent = PPO(
        model,
        clip_param=0.2,
        ppo_epoch=4,
        num_mini_batch=1,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        lr=3e-4,
        eps=1e-5,
        max_grad_norm=0.5
    )
    
    rollouts = RolloutStorage(200, 1, env_meta)
    
    env.reset()
    obs = env.reset_task()
    rollouts.obs[0].copy_(obs['node_features'])
    
    num_updates = 500 # 500 * 200 = 100,000 steps
    
    for j in range(num_updates):
        for step in range(200):
            with torch.no_grad():
                value, action, action_log_prob = model.act(obs)
                
            obs, reward, done, info = env.step(action.item())
            
            masks = torch.FloatTensor([[0.0] if done else [1.0]])
            bad_masks = torch.FloatTensor([[1.0]])
            
            rollouts.insert(obs['node_features'], action, action_log_prob, value, torch.tensor([[reward]], dtype=torch.float32), masks, bad_masks)
            
            if done:
                obs = env.reset_task()
                
        with torch.no_grad():
            next_value = model.get_value(obs).detach()
            
        rollouts.compute_returns(next_value, False, 0.99, 0.95)
        
        value_loss, action_loss, dist_entropy = agent.update(rollouts)
        rollouts.after_update()
        
        if (j + 1) % 10 == 0:
            print(f"  Update {j+1}/{num_updates} | Value Loss: {value_loss:.3f} | Action Loss: {action_loss:.3f}")
            
    os.makedirs(f'shieldroute/model/labyrinth/{arch_name}', exist_ok=True)
    torch.save(model.state_dict(), f'shieldroute/model/labyrinth/{arch_name}/macro_policy.pth')
    print(f"✅ Finished training {arch_name}")

if __name__ == '__main__':
    train_on_labyrinth('mlp', 1)
    train_on_labyrinth('gat2', 0)
