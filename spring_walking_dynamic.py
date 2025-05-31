from mass_spring_robot_config import robots
import random
import taichi as ti
import math
import numpy as np
import os
import checkpointing

vis_interval = 256
output_vis_interval = 8

random.seed(0)
np.random.seed(0)

real = ti.f64
ti.init(default_fp=real)
scalar = lambda: ti.field(dtype=real)
vec = lambda: ti.Vector.field(2, dtype=real)
ifield = lambda: ti.field(ti.i32)

LEARNING_ITERATIONS = 10
CHECKPOINTS = 20
steps = 700

checkpointer = checkpointing.dynamic_checkpoint(CHECKPOINTS)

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

def reset_evolving():
    global x, v, v_inc, hidden, center, act
    
    x = vec()
    v = vec()
    v_inc = vec()
    hidden = scalar()
    center = vec()
    act = scalar()
    
def registers_evolve():
    reset_evolving()
    checkpointer.register_evolving(1, (n_objects,), x, vec)
    checkpointer.register_evolving(1, (n_objects,), v, vec)
    checkpointer.register_evolving(1, (n_objects,), v_inc, vec)
    checkpointer.register_evolving(1, (n_hidden,), hidden, scalar)
    checkpointer.register_evolving(1, (n_springs,), act, scalar)
    checkpointer.register_evolving(0, (), center, vec)

def reset_vars():
    global loss, goal, spring_anchor_a, spring_anchor_b
    global spring_length, spring_stiffness, spring_actuation, weights1, bias1
    global weights2, bias2
    
    loss = scalar()
    goal = vec()
    spring_anchor_a = scalar()
    spring_anchor_b = scalar()
    spring_length = scalar()
    spring_stiffness = scalar()
    spring_actuation = scalar()
    weights1 = scalar()
    bias1 = scalar()
    weights2 = scalar()
    bias2 = scalar()
    
def registers():
    reset_vars()
    checkpointer.register_loss(loss)
    checkpointer.register_initial(2, (n_hidden, n_input_states()), weights1, scalar)
    checkpointer.register_initial(2, (n_springs, n_hidden), weights2, scalar)
    checkpointer.register_initial(1, (n_hidden,), bias1, scalar)
    checkpointer.register_initial(1, (n_springs,), bias2, scalar)
    checkpointer.register_constant(1, (n_springs,), spring_anchor_a, ifield)
    checkpointer.register_constant(1, (n_springs,), spring_anchor_b, ifield)
    checkpointer.register_constant(1, (n_springs,), spring_length, scalar)
    checkpointer.register_constant(1, (n_springs,), spring_stiffness, scalar)
    checkpointer.register_constant(1, (n_springs,), spring_actuation, scalar)
    checkpointer.register_constant(0, (), goal, vec)
    registers_evolve()
    
def initial_copy():
    global w1, w2, b1, b2
    w1 = np.zeros((n_hidden, n_input_states()), dtype=np.float64)
    w2 = np.zeros((n_springs, n_hidden), dtype=np.float64)
    b1 = np.zeros((n_hidden), dtype=np.float64)
    b2 = np.zeros((n_springs), dtype=np.float64)
    
def copy_vals():
    for i in range(n_hidden):
        for j in range(n_input_states()):
            w1[i, j] = np.float64(weights1[i, j])
    for i in range(n_springs):
        for j in range(n_hidden):
            w2[i, j] = np.float64(weights2[i, j])
    for i in range(n_hidden):
        b1[i] = np.float64(bias1[i])
    for i in range(n_springs):
        b2[i] = np.float64(bias2[i])
            
def load_vals():
    for i in range(n_hidden):
        for j in range(n_input_states()):
            weights1[i, j] = w1[i, j]
    for i in range(n_springs):
        for j in range(n_hidden):
            weights2[i, j] = w2[i, j] 
    for i in range(n_hidden):
        bias1[i] = b1[i]
    for i in range(n_springs):
        bias2[i] = b2[i] 

def n_input_states():
    return n_sin_waves + 4 * n_objects + 2

@ti.kernel
def compute_center(t: ti.i32, global_step: ti.i32):
    for _ in range(1):
        c = ti.Vector([0.0, 0.0], dt=real)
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
def nn2(t: ti.i32, global_step: ti.i32):
    for i in range(n_springs):
        actuation = 0.0
        for j in ti.static(range(n_hidden)):
            actuation += weights2[i, j] * hidden[t, j]
        actuation += bias2[i]
        actuation = ti.tanh(actuation)
        act[t, i] = actuation

@ti.kernel
def apply_spring_force(t: ti.i32, global_step: ti.i32):
    for i in range(n_springs):
        a = ti.i32(spring_anchor_a[i])
        b = ti.i32(spring_anchor_b[i])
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
def advance_toi(t: ti.i32, global_step: ti.i32):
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
def compute_center_bkwd(t: ti.i32, global_step: ti.i32):
    for _ in range(1):
        c = ti.Vector([0.0, 0.0])
        for i in ti.static(range(n_objects)):
            c += x[t - 1, i]
        center[t] = (1.0 / n_objects) * c

@ti.kernel
def nn1_bkwd(t: ti.i32, global_step: ti.i32):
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
def nn2_bkwd(t: ti.i32, global_step: ti.i32):
    for i in range(n_springs):
        actuation = 0.0
        for j in ti.static(range(n_hidden)):
            actuation += weights2[i, j] * hidden[t, j]
        actuation += bias2[i]
        actuation = ti.tanh(actuation)
        act[t, i] = actuation

@ti.kernel
def apply_spring_force_bkwd(t: ti.i32, global_step: ti.i32):
    for i in range(n_springs):
        a = ti.i32(spring_anchor_a[i])
        b = ti.i32(spring_anchor_b[i])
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
def advance_toi_bkwd(t: ti.i32, global_step: ti.i32):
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
def advance_no_toi(t: ti.i32, global_step: ti.i32):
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
def compute_loss():
    loss[None] = -x[1, head_id][0]

gui = ti.GUI("Mass Spring Robot", (512, 512), background_color=0xFFFFFF)
            
def setup_len(objects, springs):
    global n_objects, n_springs, object_init
    object_init = objects
    n_objects = len(objects)
    n_springs = len(springs)

def setup_robot(objects, springs):
    # allocate_fields()
    goal[None] = [0.9, 0.2]

    for i in range(n_springs):
        s = springs[i]
        spring_anchor_a[i] = s[0]
        spring_anchor_b[i] = s[1]
        spring_length[i] = s[2]
        spring_stiffness[i] = s[3]
        spring_actuation[i] = s[4]

def init_reg():
    for i in range(n_hidden):
        for j in range(n_input_states()):
            w1[i, j] = np.random.randn() * math.sqrt(
                2 / (n_hidden + n_input_states())) * 2

    for i in range(n_springs):
        for j in range(n_hidden):
            w2[i, j] = np.random.randn() * math.sqrt(
                2 / (n_hidden + n_springs)) * 3

def init_vals():
    for i in range(n_objects):
        x[0, i] = object_init[i]
    setup_robot(*robots[3]())
    
def end_cond() -> bool:
    return checkpointer.global_iteration >= steps + 1
        
def optimize():
    init_reg()
    for iter in range(LEARNING_ITERATIONS):
        registers()
        checkpointer.train_iter(end_cond)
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
        
        copy_vals()
        
if __name__ == '__main__':
    setup_len(*robots[3]())
    checkpointer.add_initial_copy_func(load_vals)
    checkpointer.add_initialize_no_grad(init_vals)
    checkpointer.add_loss_func(compute_loss)
    checkpointer.add_step(compute_center)
    checkpointer.add_step(nn1)
    checkpointer.add_step(nn2)
    checkpointer.add_step(apply_spring_force)
    checkpointer.add_step(advance_toi)
    checkpointer.add_step_copy(compute_center_bkwd)
    checkpointer.add_step_copy(nn1_bkwd)
    checkpointer.add_step_copy(nn2_bkwd)
    checkpointer.add_step_copy(apply_spring_force_bkwd)
    checkpointer.add_step_copy(advance_toi_bkwd)
    checkpointer.add_evolve_reset_func(registers_evolve)
    
    initial_copy()
    
    optimize()
    
    #TODO: FIX FORWARD VISUALIZATION TO WORK WITH CHECKPOINTING
