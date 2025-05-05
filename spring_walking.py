from mass_spring_robot_config import robots
import random
import taichi as ti
import math
import numpy as np
import os

vis_interval = 256
output_vis_interval = 8

random.seed(0)
np.random.seed(0)

real = ti.f64
ti.init(default_fp=real)
scalar = lambda: ti.field(dtype=real)
vec = lambda: ti.Vector.field(2, dtype=real)


LEARNING_ITERATIONS = 10
CHECKPOINTS = 20
steps = 700
assert steps % CHECKPOINTS == 0, 'SUBDIVISIONS SHOULD NOT BE A DECIMAL'
SUB_ITERATIONS = int(steps / CHECKPOINTS)

dt = 0.004
learning_rate = 25
use_toi = True

head_id = 0

n_objects = 0
elasticity = 0.0
ground_height = 0.1
gravity = -4.8
friction = 2.5

gradient_clip = 1
spring_omega = 10
damping = 15

n_springs = 0
n_sin_waves = 10
n_hidden = 32

loss = scalar()
x = vec()
v = vec()
v_inc = vec()
goal = vec()
spring_anchor_a = ti.field(ti.i32)
spring_anchor_b = ti.field(ti.i32)
spring_length = scalar()
spring_stiffness = scalar()
spring_actuation = scalar()
weights1 = scalar()
bias1 = scalar()
weights2 = scalar()
bias2 = scalar()
hidden = scalar()
center = vec()
act = scalar()

checkpoints = {
    'x': vec(),
    'v': vec(),
    'v_inc': vec(),
    'hidden': scalar(),
    'act': scalar(), 
    'center': vec()
}

def n_input_states():
    return n_sin_waves + 4 * n_objects + 2


def allocate_fields():
    ti.root.dense(ti.i, n_springs).place(spring_anchor_a, spring_anchor_b,
                                         spring_length, spring_stiffness,
                                         spring_actuation)
    ti.root.dense(ti.ij, (n_hidden, n_input_states())).place(weights1)
    ti.root.dense(ti.i, n_hidden).place(bias1)
    ti.root.dense(ti.ij, (n_springs, n_hidden)).place(weights2)
    ti.root.dense(ti.i, n_springs).place(bias2)
    
    ti.root.dense(ti.i, SUB_ITERATIONS + 1).dense(ti.j, n_objects).place(x, v, v_inc)
    ti.root.dense(ti.ij, (SUB_ITERATIONS + 1, n_hidden)).place(hidden)
    ti.root.dense(ti.ij, (SUB_ITERATIONS + 1, n_springs)).place(act)
    ti.root.dense(ti.i, SUB_ITERATIONS + 1).place(center)
    
    ti.root.place(loss, goal)
    
    ti.root.dense(ti.i, CHECKPOINTS + 1).dense(ti.j, n_objects).place(checkpoints['x'], checkpoints['v'], checkpoints['v_inc'])
    ti.root.dense(ti.ij, (CHECKPOINTS + 1, n_hidden)).place(checkpoints['hidden'])
    ti.root.dense(ti.ij, (CHECKPOINTS + 1, n_springs)).place(checkpoints['act'])
    ti.root.dense(ti.i, CHECKPOINTS + 1).place(checkpoints['center'])
    
    ti.root.lazy_grad()

@ti.kernel
def compute_center(t: ti.i32):
    for _ in range(1):
        c = ti.Vector([0.0, 0.0])
        for i in ti.static(range(n_objects)):
            c += x[t - 1, i]
        center[t] = (1.0 / n_objects) * c


@ti.kernel
def nn1(t: ti.i32, global_step: ti.i32):
    for i in range(n_hidden):
        actuation = 0.0
        for j in ti.static(range(n_sin_waves)):
            actuation += weights1[i, j] * ti.sin(spring_omega * (global_step - 1) * dt + 2 * math.pi / n_sin_waves * j)
        for j in ti.static(range(n_objects)):
            offset = x[t - 1, j] - center[t]
            # use a smaller weight since there are too many of them
            actuation += weights1[i, j * 4 + n_sin_waves] * offset[0] * 0.05
            actuation += weights1[i, j * 4 + n_sin_waves + 1] * offset[1] * 0.05
            actuation += weights1[i, j * 4 + n_sin_waves + 2] * v[t - 1, j][0] * 0.05
            actuation += weights1[i, j * 4 + n_sin_waves + 3] * v[t - 1, j][1] * 0.05
        actuation += weights1[i, n_objects * 4 +
                              n_sin_waves] * (goal[None][0] - center[t][0])
        actuation += weights1[i, n_objects * 4 + n_sin_waves +
                              1] * (goal[None][1] - center[t][1])
        actuation += bias1[i]
        actuation = ti.tanh(actuation)
        hidden[t, i] = actuation


@ti.kernel
def nn2(t: ti.i32):
    for i in range(n_springs):
        actuation = 0.0
        for j in ti.static(range(n_hidden)):
            actuation += weights2[i, j] * hidden[t, j]
        actuation += bias2[i]
        actuation = ti.tanh(actuation)
        act[t, i] = actuation


@ti.kernel
def apply_spring_force(t: ti.i32):
    for i in range(n_springs):
        a = spring_anchor_a[i]
        b = spring_anchor_b[i]
        pos_a = x[t - 1, a]
        pos_b = x[t - 1, b]
        dist = pos_a - pos_b
        length = dist.norm() + 1e-4

        target_length = spring_length[i] * (1.0 +
                                            spring_actuation[i] * act[t, i])
        impulse = dt * (length - target_length) * spring_stiffness[i] / length * dist

        ti.atomic_add(v_inc[t, a], -impulse)
        ti.atomic_add(v_inc[t, b], impulse)
        

@ti.kernel
def advance_toi(t: ti.i32):
    for i in range(n_objects):
        s = ti.exp(-dt * damping)
        old_v = s * v[t - 1, i] + dt * gravity * ti.Vector([0.0, 1.0]) + v_inc[t, i]
        old_x = x[t - 1, i]
        new_x = old_x + dt * old_v
        toi = 0.0
        new_v = old_v
        if new_x[1] < ground_height and old_v[1] < -1e-4:
            toi = -(old_x[1] - ground_height) / old_v[1]
            new_v = ti.Vector([0.0, 0.0])
        new_x = old_x + toi * old_v + (dt - toi) * new_v

        v[t, i] = new_v
        x[t, i] = new_x


@ti.kernel
def advance_no_toi(t: ti.i32):
    for i in range(n_objects):
        s = ti.exp(-dt * damping)
        old_v = s * v[t - 1, i] + dt * gravity * ti.Vector([0.0, 1.0
                                                            ]) + v_inc[t, i]
        old_x = x[t - 1, i]
        new_v = old_v
        depth = old_x[1] - ground_height
        if depth < 0 and new_v[1] < 0:
            # friction projection
            new_v[0] = 0
            new_v[1] = 0
        new_x = old_x + dt * new_v
        v[t, i] = new_v
        x[t, i] = new_x


@ti.kernel
def compute_loss(t: ti.i32):
    loss[None] = -x[t, head_id][0]

gui = ti.GUI("Mass Spring Robot", (512, 512), background_color=0xFFFFFF)

def forward_vis(output=None, visualize=True):
    goal[None] = [0.9, 0.2]

    interval = vis_interval
    if output:
        interval = output_vis_interval
        os.makedirs('mass_spring/{}/'.format(output), exist_ok=True)

    for s in range(CHECKPOINTS):
        reset_sim()
        load_state(s)
        
        for t in range(1, SUB_ITERATIONS + 1):
            compute_center(t)
            nn1(t, SUB_ITERATIONS * s + t)
            nn2(t)
            apply_spring_force(t)
            if use_toi:
                advance_toi(t)
            else:
                advance_no_toi(t)
                
            if (t + 1) % interval == 0 and visualize:
                gui.line(begin=(0, ground_height),
                        end=(1, ground_height),
                        color=0x0,
                        radius=3)

                def circle(x, y, color):
                    gui.circle((x, y), ti.rgb_to_hex(color), 7)

                for i in range(n_springs):

                    def get_pt(x):
                        return (x[0], x[1])

                    a = act[t - 1, i] * 0.5
                    r = 2
                    if spring_actuation[i] == 0:
                        a = 0
                        c = 0x222222
                    else:
                        r = 4
                        c = ti.rgb_to_hex((0.5 + a, 0.5 - abs(a), 0.5 - a))
                    gui.line(begin=get_pt(x[t, spring_anchor_a[i]]),
                            end=get_pt(x[t, spring_anchor_b[i]]),
                            radius=r,
                            color=c)

                for i in range(n_objects):
                    color = (0.4, 0.6, 0.6)
                    if i == head_id:
                        color = (0.8, 0.2, 0.3)
                    circle(x[t, i][0], x[t, i][1], color)

                if output:
                    gui.show('mass_spring/{}/{:04d}.png'.format(output, t))
                else:
                    gui.show()
        
        save_state(s + 1)

@ti.kernel
def clear_states():
    for t in range(0, SUB_ITERATIONS + 1):
        for i in range(0, n_objects):
            v_inc[t, i] = ti.Vector([0.0, 0.0])

def setup_robot(objects, springs):
    global n_objects, n_springs, object_init
    object_init = objects
    n_objects = len(objects)
    n_springs = len(springs)
    allocate_fields()
    goal[None] = [0.9, 0.2]

    for i in range(n_springs):
        s = springs[i]
        spring_anchor_a[i] = s[0]
        spring_anchor_b[i] = s[1]
        spring_length[i] = s[2]
        spring_stiffness[i] = s[3]
        spring_actuation[i] = s[4]
        
    '''
   'x': vec(),
    'v': vec(),
    'v_inc': vec(),
    'hidden': scalar(),
    'act': scalar(), 
    'center': vec()
    '''
        
@ti.kernel
def reset_sim():
    for t in range(SUB_ITERATIONS + 1):
        center[t][0] = 0
        center[t][1] = 0
        for i in range(n_objects):
            x[t, i][0] = 0
            x[t, i][1] = 0
            v[t, i][0] = 0
            v[t, i][1] = 0
            v_inc[t, i][0] = 0
            v_inc[t, i][1] = 0
        for i in range(n_hidden):
            hidden[t, i] = 0
        for i in range(n_springs):
            act[t, i] = 0

@ti.kernel
def reset_cp():
    for s in range(CHECKPOINTS + 1):
        checkpoints['center'][s][0] = 0
        checkpoints['center'][s][1] = 0
        checkpoints['center'].grad[s][0] = 0
        checkpoints['center'].grad[s][1] = 0
        for i in range(n_objects):
            checkpoints['x'][s, i][0] = 0
            checkpoints['x'][s, i][1] = 0
            checkpoints['v'][s, i][0] = 0
            checkpoints['v'][s, i][1] = 0
            checkpoints['v_inc'][s, i][0] = 0
            checkpoints['v_inc'][s, i][1] = 0
            checkpoints['x'].grad[s, i][0] = 0
            checkpoints['x'].grad[s, i][1] = 0
            checkpoints['v'].grad[s, i][0] = 0
            checkpoints['v'].grad[s, i][1] = 0
            checkpoints['v_inc'].grad[s, i][0] = 0
            checkpoints['v_inc'].grad[s, i][1] = 0
        for i in range(n_hidden):
            checkpoints['hidden'][s, i] = 0
            checkpoints['hidden'].grad[s, i] = 0
        for i in range(n_springs):
            checkpoints['act'][s, i] = 0
            checkpoints['act'].grad[s, i] = 0
            
@ti.kernel
def reset_grads():
    for t in range(SUB_ITERATIONS + 1):
        center.grad[t][0] = 0
        center.grad[t][1] = 0
        for i in range(n_objects):
            x.grad[t, i][0] = 0
            x.grad[t, i][1] = 0
            v.grad[t, i][0] = 0
            v.grad[t, i][1] = 0
            v_inc.grad[t, i][0] = 0
            v_inc.grad[t, i][1] = 0
        for i in range(n_hidden):
            hidden.grad[t, i] = 0
        for i in range(n_springs):
            act.grad[t, i] = 0
            
@ti.kernel
def load_state(s: int):
    center[0][0] = checkpoints['center'][s][0]
    center[0][1] = checkpoints['center'][s][1]
    for i in range(n_objects):
        x[0, i][0] = checkpoints['x'][s, i][0]
        x[0, i][1] = checkpoints['x'][s, i][1]
        v[0, i][0] = checkpoints['v'][s, i][0]
        v[0, i][1] = checkpoints['v'][s, i][1]
        v_inc[0, i][0] = checkpoints['v_inc'][s, i][0]
        v_inc[0, i][1] = checkpoints['v_inc'][s, i][1]
    for i in range(n_hidden):
        hidden[0, i] = checkpoints['hidden'][s, i]
    for i in range(n_springs):
        act[0, i] = checkpoints['act'][s, i]
        
@ti.kernel
def save_state(s: int):
    checkpoints['center'][s][0] = center[SUB_ITERATIONS][0]
    checkpoints['center'][s][1] = center[SUB_ITERATIONS][1]
    for i in range(n_objects):
        checkpoints['x'][s, i][0] = x[SUB_ITERATIONS, i][0] 
        checkpoints['x'][s, i][1] = x[SUB_ITERATIONS, i][1]  
        checkpoints['v'][s, i][0] = v[SUB_ITERATIONS, i][0] 
        checkpoints['v'][s, i][1] = v[SUB_ITERATIONS, i][1] 
        checkpoints['v_inc'][s, i][0] = v_inc[SUB_ITERATIONS, i][0]  
        checkpoints['v_inc'][s, i][1] = v_inc[SUB_ITERATIONS, i][1]  
    for i in range(n_hidden):
      checkpoints['hidden'][s, i] = hidden[SUB_ITERATIONS, i] 
    for i in range(n_springs):
        checkpoints['act'][s, i] = act[SUB_ITERATIONS, i]  

@ti.kernel
def load_grad(s: int):
    center.grad[SUB_ITERATIONS][0] = checkpoints['center'].grad[s][0]
    center.grad[SUB_ITERATIONS][1] = checkpoints['center'].grad[s][1]
    for i in range(n_objects):
        x.grad[SUB_ITERATIONS, i][0] = checkpoints['x'].grad[s, i][0]
        x.grad[SUB_ITERATIONS, i][1] = checkpoints['x'].grad[s, i][1]
        v.grad[SUB_ITERATIONS, i][0] = checkpoints['v'].grad[s, i][0]
        v.grad[SUB_ITERATIONS, i][1] = checkpoints['v'].grad[s, i][1]
        v_inc.grad[SUB_ITERATIONS, i][0] = checkpoints['v_inc'].grad[s, i][0]
        v_inc.grad[SUB_ITERATIONS, i][1] = checkpoints['v_inc'].grad[s, i][1]
    for i in range(n_hidden):
        hidden.grad[SUB_ITERATIONS, i] = checkpoints['hidden'].grad[s, i]
    for i in range(n_springs):
        act.grad[SUB_ITERATIONS, i] = checkpoints['act'].grad[s, i]
        
@ti.kernel
def save_grad(s: int):
    checkpoints['center'].grad[s][0] = center.grad[0][0]
    checkpoints['center'].grad[s][1] = center.grad[0][1]
    for i in range(n_objects):
        checkpoints['x'].grad[s, i][0] = x.grad[0, i][0] 
        checkpoints['x'].grad[s, i][1] = x.grad[0, i][1]  
        checkpoints['v'].grad[s, i][0] = v.grad[0, i][0] 
        checkpoints['v'].grad[s, i][1] = v.grad[0, i][1] 
        checkpoints['v_inc'].grad[s, i][0] = v_inc.grad[0, i][0]  
        checkpoints['v_inc'].grad[s, i][1] = v_inc.grad[0, i][1]  
    for i in range(n_hidden):
      checkpoints['hidden'].grad[s, i] = hidden.grad[0, i] 
    for i in range(n_springs):
        checkpoints['act'].grad[s, i] = act.grad[0, i]
        
@ti.kernel
def save_last_grads():
    checkpoints['center'].grad[CHECKPOINTS][0] = center.grad[SUB_ITERATIONS][0]
    checkpoints['center'].grad[CHECKPOINTS][1] = center.grad[SUB_ITERATIONS][1]
    for i in range(n_objects):
        checkpoints['x'].grad[CHECKPOINTS, i][1] = x.grad[SUB_ITERATIONS, i][1]  
        checkpoints['x'].grad[CHECKPOINTS, i][0] = x.grad[SUB_ITERATIONS, i][0] 
        checkpoints['v'].grad[CHECKPOINTS, i][0] = v.grad[SUB_ITERATIONS, i][0] 
        checkpoints['v'].grad[CHECKPOINTS, i][1] = v.grad[SUB_ITERATIONS, i][1] 
        checkpoints['v_inc'].grad[CHECKPOINTS, i][0] = v_inc.grad[SUB_ITERATIONS, i][0]  
        checkpoints['v_inc'].grad[CHECKPOINTS, i][1] = v_inc.grad[SUB_ITERATIONS, i][1]  
    for i in range(n_hidden):
      checkpoints['hidden'].grad[CHECKPOINTS, i] = hidden.grad[SUB_ITERATIONS, i] 
    for i in range(n_springs):
        checkpoints['act'].grad[CHECKPOINTS, i] = act.grad[SUB_ITERATIONS, i]

@ti.ad.grad_replaced
def substep(s: int):
    reset_sim()
    load_state(s)
    
    for t in range(1, SUB_ITERATIONS + 1):
        compute_center(t)
        nn1(t, SUB_ITERATIONS * s + t)
        nn2(t)
        apply_spring_force(t)
        if use_toi:
            advance_toi(t)
        else:
            advance_no_toi(t)
    
    save_state(s + 1)
    
@ti.ad.grad_for(substep)
def substep_grad(s: int):
    reset_sim()
    load_state(s)
    
    for t in range(1, SUB_ITERATIONS + 1):
        compute_center(t)
        nn1(t, SUB_ITERATIONS * s + t)
        nn2(t)
        apply_spring_force(t)
        if use_toi:
            advance_toi(t)
        else:
            advance_no_toi(t)
    
    load_grad(s + 1)
        
    for t in range(SUB_ITERATIONS, 0, -1):
        if use_toi:
            advance_toi.grad(t)
        else:
            advance_no_toi.grad(t)
        apply_spring_force.grad(t)
        nn2.grad(t)
        nn1.grad(t, SUB_ITERATIONS * s + t)
        compute_center.grad(t)
        
    save_grad(s)
    reset_grads()


def optimize():

    for i in range(n_hidden):
        for j in range(n_input_states()):
            weights1[i, j] = np.random.randn() * math.sqrt(
                2 / (n_hidden + n_input_states())) * 2

    for i in range(n_springs):
        for j in range(n_hidden):
            weights2[i, j] = np.random.randn() * math.sqrt(
                2 / (n_hidden + n_springs)) * 3

    for iter in range(LEARNING_ITERATIONS):
        clear_states()
        reset_cp()
        
        #inital condition
        for i in range(n_objects):
            checkpoints['x'][0, i] = object_init[i]
            
        for s in range(CHECKPOINTS):
            substep(s)
        with ti.ad.Tape(loss):
            compute_loss(SUB_ITERATIONS)
        save_last_grads()
        for s in range(CHECKPOINTS - 1, -1, -1):
            substep.grad(s)

        print('Iter=', iter, 'Loss=', loss[None])

        total_norm_sqr = 0
        for i in range(n_hidden):
            for j in range(n_input_states()):
                total_norm_sqr += weights1.grad[i, j]**2
            total_norm_sqr += bias1.grad[i]**2

        for i in range(n_springs):
            for j in range(n_hidden):
                total_norm_sqr += weights2.grad[i, j]**2
            total_norm_sqr += bias2.grad[i]**2

        gradient_clip = 0.2
        scale = gradient_clip / (total_norm_sqr**0.5 + 1e-6)
        for i in range(n_hidden):
            for j in range(n_input_states()):
                weights1[i, j] -= scale * weights1.grad[i, j]
            bias1[i] -= scale * bias1.grad[i]

        for i in range(n_springs):
            for j in range(n_hidden):
                weights2[i, j] -= scale * weights2.grad[i, j]
            bias2[i] -= scale * bias2.grad[i]

if __name__ == '__main__':
    setup_robot(*robots[3]())

    optimize()
    clear_states()
    
    #TODO: FIX FORWARD VISUALIZATION TO WORK WITH CHECKPOINTING
    forward_vis('final{}'.format(3))