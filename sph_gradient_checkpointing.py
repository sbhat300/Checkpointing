import numpy as np
import taichi as ti
import checkpointing

ti.init(arch=ti.cpu, random_seed=5)
np.random.seed(0)

dtype_f_np = np.float32
real = ti.f32
scalar = lambda: ti.field(dtype=real)
vec = lambda: ti.Vector.field(3, dtype=real)

steps = 128
CHECKPOINTS = 8

@ti.data_oriented
class SGD:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr

    def step(self):
        for w in self.params:
            self._step(w)

    @ti.kernel
    def _step(self, w: ti.template()):
        for I in ti.grouped(w):
            w[I] -= ti.min(ti.max(w.grad[I], -20.0), 20.0) * self.lr

    def zero_grad(self):
        for w in self.params:
            w.grad.fill(0.0)

@ti.data_oriented
class Linear:
    def __init__(
        self,
        n_models,
        batch_size,
        n_steps,
        n_input,
        n_hidden,
        n_output,
        needs_grad=False,
        activation=False,
    ):
        self.n_models = n_models
        self.batch_size = batch_size
        self.n_steps = n_steps
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.activation = activation

        self.hidden = scalar()
        self.output = scalar()
        self.weights1 = scalar()
        self.bias1 = scalar()
        
        if needs_grad:
            ti.root.lazy_grad()
    
    def parameters(self):
        return [self.weights1, self.bias1]

    @ti.kernel
    def weights_init(self):
        q1 = ti.sqrt(6 / self.n_input) * 0.01
        for model_id, i, j in ti.ndrange(self.n_models, self.n_hidden, self.n_input):
            self.weights1[model_id, i, j] = (ti.random() * 2 - 1) * q1

    @ti.kernel
    def forward1(self, t: ti.i32, global_iter: int):
        for model_id, k, i, j in ti.ndrange(self.n_models, self.batch_size, self.n_hidden, self.n_input):
            self.hidden[t - 1, model_id, k, i] += self.weights1[model_id, i, j] * input_states[t - 1, model_id, k, j]
        if ti.static(self.activation):
            for model_id, k, i in ti.ndrange(self.n_models, self.batch_size, self.n_hidden):
                self.output[t - 1, model_id, k, i] = ti.tanh(self.hidden[t - 1, model_id, k, i] + self.bias1[model_id, i])
        else:
            for model_id, k, i in ti.ndrange(self.n_models, self.batch_size, self.n_hidden):
                self.output[t - 1, model_id, k, i] = self.hidden[t - 1, model_id, k, i] + self.bias1[model_id, i]
                
    @ti.kernel
    def forward2(self, t: ti.i32, global_iter: int):
        for model_id, k, i, j in ti.ndrange(self.n_models, self.batch_size, self.n_hidden, self.n_input):
            self.hidden[t - 1, model_id, k, i] += self.weights1[model_id, i, j] * fc1.output[t - 1, model_id, k, j]
        if ti.static(self.activation):
            for model_id, k, i in ti.ndrange(self.n_models, self.batch_size, self.n_hidden):
                self.output[t - 1, model_id, k, i] = ti.tanh(self.hidden[t - 1, model_id, k, i] + self.bias1[model_id, i])
        else:
            for model_id, k, i in ti.ndrange(self.n_models, self.batch_size, self.n_hidden):
                self.output[t - 1, model_id, k, i] = self.hidden[t - 1, model_id, k, i] + self.bias1[model_id, i]

    @ti.kernel
    def clear(self):
        for I in ti.grouped(self.hidden):
            self.hidden[I] = 0.0
        for I in ti.grouped(self.output):
            self.output[I] = 0.0

model_num = 1
n_input = 3
n_hidden = 32
n_output = 16
n_output_act = 3
learning_rate = 1e-3
def init_nn_model():
    global BATCH_SIZE, steps, fc1, fc2
    global training_sample_num, training_data
    global optimizer
    # NN model
    
    BATCH_SIZE = 1
    fc1 = Linear(
        n_models=model_num,
        batch_size=BATCH_SIZE,
        n_steps=steps,
        n_input=n_input,
        n_hidden=n_hidden,
        n_output=n_output,
        needs_grad=True,
        activation=False,
    )
    fc2 = Linear(
        n_models=model_num,
        batch_size=BATCH_SIZE,
        n_steps=steps,
        n_input=n_output,
        n_hidden=n_hidden,
        n_output=n_output_act,
        needs_grad=True,
        activation=True,
    )

    # Training data generation
    sample_num = 25
    x_range = (0.05, 0.45)
    y_range = (0.4, 1.0)
    z_range = (0.05, 0.45)

    def targets_generation(num, x_range_, y_range_, z_range_):
        low = np.array([x_range_[0], y_range_[0], z_range_[0]])
        high = np.array([x_range_[1], y_range_[1], z_range_[1]])
        return np.array([np.random.uniform(low=low, high=high) for _ in range(num)])

    all_data = targets_generation(sample_num, x_range, y_range, z_range)
    training_sample_num = 4
    training_data = all_data[:training_sample_num, :]

def init_start():
    init_nn_model()
    # Simulation configuration
    
particle_radius = 0.01
particle_diameter = particle_radius * 2
H = 4.0 * particle_radius
rest_density = 1000.0
mass = rest_density * particle_diameter * particle_diameter * particle_diameter * 0.8
pressure_scale = 10000.0
viscosity_scale = 0.1 * 3
tension_scale = 0.005
gamma = 1.0
substeps = 5
dt = 0.016 / substeps
eps = 1e-6
damping = 0.5
pi = 3.1415926535

boundary_box_np = np.array([[0, 0, 0], [0.5, 1.5, 0.5]], dtype=dtype_f_np)
spawn_box_np = np.array([[0.0, 0.0, 0.0], [0.5, 0.05, 0.5]], dtype=dtype_f_np)
target_box_np = np.array([[0.15, 0.90, 0.15], [0.2, 0.95, 0.2]], dtype=dtype_f_np)
jet_force_max = ti.Vector([9.81 * 3, 9.81 * 10, 9.81 * 3])
# Simulation parameters
N_np = ((spawn_box_np[1] - spawn_box_np[0]) / particle_diameter + 1).astype(int)
N_target_np = ((target_box_np[1] - target_box_np[0]) / particle_diameter + 1).astype(int)
N_fluid = ti.Vector([N_np[0], N_np[1], N_np[2]])
N_target = ti.Vector([N_target_np[0], N_target_np[1], N_target_np[2]])
gravity = ti.Vector([0.0, -9.8, 0.0])
fluid_particle_num = N_np[0] * N_np[1] * N_np[2]
target_particle_num = N_target_np[0] * N_target_np[1] * N_target_np[2]
particle_num = fluid_particle_num + target_particle_num
print(f"Particle num: {particle_num}")

target_centers = vec()
input_states = scalar()
min_dist = scalar()
max_dist = scalar()
max_height = scalar()
max_left = scalar()
max_right = scalar()
F_pos = vec()
F_vel = vec()
F_acc = vec()
col = vec()
material = scalar()
den = scalar()
pre = scalar()
boundary_box = vec()
spawn_box = vec()
target_box = vec()
loss = scalar()
F_jet_force = vec()

@ti.func
def W_poly6(R, h):
    r = R.norm(eps)
    res = 0.0
    if r <= h:
        h2 = h * h
        h4 = h2 * h2
        h9 = h4 * h4 * h
        h2_r2 = h2 - r * r
        res = 315.0 / (64 * pi * h9) * h2_r2 * h2_r2 * h2_r2
    else:
        res = 0.0
    return res

@ti.func
def W_spiky_gradient(R, h):
    r = R.norm(eps)
    res = ti.Vector([0.0, 0.0, 0.0])
    if r == 0.0:
        res = ti.Vector([0.0, 0.0, 0.0])
    elif r <= h:
        h3 = h * h * h
        h6 = h3 * h3
        h_r = h - r
        res = -45.0 / (pi * h6) * h_r * h_r * (R / r)
    else:
        res = ti.Vector([0.0, 0.0, 0.0])
    return res


W = W_poly6
W_gradient = W_spiky_gradient


@ti.kernel
def initialize_fluid_particle():
    # Allocate fluid
    for bs, i in ti.ndrange(BATCH_SIZE, fluid_particle_num):
        F_pos[0, bs, i] = (
            ti.Vector(
                [
                    int(i % N_fluid[0]),
                    int(i / N_fluid[0]) % N_fluid[1],
                    int(i / N_fluid[0] / N_fluid[1] % N_fluid[2]),
                ]
            )
            * particle_diameter
            + spawn_box[0]
        )
        F_vel[0, bs, i] = ti.Vector([0.0, 0.0, 0.0])
        material[i] = 0
        col[i] = ti.Vector([0.4, 0.7, 1.0])
        F_acc.grad[0, bs, i] = ti.Vector([0.0, 0.0, 0.0])
        F_pos.grad[0, bs, i] = ti.Vector([0.0, 0.0, 0.0])
        F_vel.grad[0, bs, i] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def initialize_dists():
    for bs in range(BATCH_SIZE):
        min_dist[bs] = 1000.0
        max_height[bs] = 0.0
        max_left[bs] = 0.0
        max_right[bs] = 0.0


@ti.kernel
def initialize_target_particle(t: ti.int32, pos: ti.template(), N_target_: ti.template(), current_pos: ti.int32):
    # Allocate target cube
    for bs, i in ti.ndrange(BATCH_SIZE, (fluid_particle_num, fluid_particle_num + target_particle_num)):
        pos[bs, t, i] = (
            ti.Vector(
                [
                    int(i % N_target_[0]),
                    int(i / N_target_[0]) % N_target_[1],
                    int(i / N_target_[0] / N_target_[1] % N_target_[2]),
                ]
            )
            * particle_diameter
            + target_centers[current_pos]
        )
        F_vel[t, bs, i] = ti.Vector([0.0, 0.0, 0.0])
        material[i] = 1
        col[i] = ti.Vector([1.0, 0.65, 0.0])
        F_acc.grad[t, bs, i] = ti.Vector([0.0, 0.0, 0.0])
        pos.grad[bs, t, i] = ti.Vector([0.0, 0.0, 0.0])
        F_vel.grad[t, bs, i] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def initialize_density(t: ti.int32, global_iter: int):
    for bs, i in ti.ndrange(BATCH_SIZE, particle_num):
        den[t - 1, bs, i] = 0.0


@ti.kernel
def update_density(t: ti.int32, global_iter: int):
    for bs, i in ti.ndrange(BATCH_SIZE, particle_num):
        for j in range(particle_num):
            R = F_pos[t - 1, bs, i] - F_pos[t - 1, bs, j]
            den[t - 1, bs, i] += mass * W(R, H)


@ti.kernel
def update_pressure(t: ti.int32, global_iter: int):
    for bs, i in ti.ndrange(BATCH_SIZE, particle_num):
        pre[t - 1, bs, i] = pressure_scale * ti.max(pow(den[t - 1, bs, i] / rest_density, gamma) - 1, 0)


@ti.kernel
def controller_output(t: ti.int32, global_iter: int):
    for bs in range(BATCH_SIZE):
        for j in ti.static(range(3)):
            F_jet_force[t - 1, bs][j] = fc2.output[0, t - 1, bs, j] * jet_force_max[j]


@ti.kernel
def apply_force(t: ti.int32, global_iter: int):
    for bs, i in ti.ndrange(BATCH_SIZE, particle_num):
        if material[i] == 1:
            F_acc[t - 1, bs, i] = ti.Vector([0.0, 0.0, 0.0])
        else:
            if (
                F_pos[t - 1, bs, i][0] > 0.2
                and F_pos[t - 1, bs, i][0] < 0.3
                and F_pos[t - 1, bs, i][1] < 0.2
                and F_pos[t - 1, bs, i][2] > 0.2
                and F_pos[t - 1, bs, i][2] < 0.3
            ):
                indicator = (steps - global_iter + 1) // (steps // 2)
                F_acc[t - 1, bs, i] = F_jet_force[t - 1, bs] + gravity + indicator * (-gravity) * 0.1
            else:
                F_acc[t - 1, bs, i] = gravity


@ti.kernel
def update_force(t: ti.int32, global_iter: int):
    for bs, i in ti.ndrange(BATCH_SIZE, particle_num):
        for j in range(particle_num):
            R = F_pos[t - 1, bs, i] - F_pos[t - 1, bs, j]
            # Pressure forces
            F_acc[t - 1, bs, i] += (
                -mass
                * (pre[t - 1, bs, i] / (den[t - 1, bs, i] * den[t - 1, bs, i]) + pre[t - 1, bs, j] / (den[t - 1, bs, j] * den[t - 1, bs, j]))
                * W_gradient(R, H)
            )

            # Viscosity forces
            F_acc[t - 1, bs, i] += (
                viscosity_scale
                * mass
                * (F_vel[t - 1, bs, i] - F_vel[t - 1, bs, j]).dot(R)
                / (R.norm(eps) + 0.01 * H * H)
                / den[t - 1, bs, j]
                * W_gradient(R, H)
            )


@ti.kernel
def advance(t: ti.int32, global_iter: int):
    for bs, i in ti.ndrange(BATCH_SIZE, particle_num):
        if material[i] == 0:
            F_vel[t, bs, i] = F_vel[t - 1, bs, i] + F_acc[t - 1, bs, i] * dt
        F_pos[t, bs, i] = F_pos[t - 1, bs, i] + F_vel[t, bs, i] * dt


@ti.kernel
def boundary_handle(t: ti.int32, global_iter: int):
    for bs, i in ti.ndrange(BATCH_SIZE, particle_num):
        collision_normal = ti.Vector([0.0, 0.0, 0.0])
        for j in ti.static(range(3)):
            if F_pos[t, bs, i][j] < boundary_box[0][j]:
                F_pos[t, bs, i][j] = boundary_box[0][j]
                collision_normal[j] += -1.0
        for j in ti.static(range(3)):
            if F_pos[t, bs, i][j] > boundary_box[1][j]:
                F_pos[t, bs, i][j] = boundary_box[1][j]
                collision_normal[j] += 1.0
        collision_normal_length = collision_normal.norm()
        if collision_normal_length > eps:
            collision_normal /= collision_normal_length
            F_vel[t, bs, i] -= (1.0 + damping) * collision_normal.dot(F_vel[t, bs, i]) * collision_normal


@ti.kernel
def compute_dist(t: ti.int32, global_iter: int):
    for bs, i in ti.ndrange(BATCH_SIZE, particle_num):
        if material[i] == 0:
            dist = 0.0
            for j in ti.static(range(3)):
                dist += (F_pos[t, bs, i][j] - target_centers[bs][j]) ** 2
            dist_sqr = ti.sqrt(dist)
            ti.atomic_min(min_dist[bs], dist_sqr)
            ti.atomic_max(max_height[bs], F_pos[t, bs, i][1])
            ti.atomic_max(max_left[bs], F_pos[t, bs, i][0])
            ti.atomic_max(max_right[bs], F_pos[t, bs, i][2])

@ti.kernel
def compute_loss():
    for bs in range(BATCH_SIZE):
        max_dist[bs] = ti.sqrt(
            (max_left[bs] - target_centers[bs][0]) ** 2
            + (max_right[bs] - target_centers[bs][2]) ** 2
            + (max_height[bs] - target_centers[bs][1]) ** 2
        )
        loss[None] += (min_dist[bs] + 0.2 * max_dist[bs]) / BATCH_SIZE

@ti.kernel
def fill_target_centers(current_pos: ti.int32, data: ti.types.ndarray()):
    for i in range(current_pos, current_pos + BATCH_SIZE):
        for j in ti.static(range(3)):
            target_centers[i][j] = data[i, j]
    print("target_centers ", target_centers[current_pos])


@ti.kernel
def fill_input_states(current_pos: ti.int32):
    for t, bs in ti.ndrange(steps, (current_pos, current_pos + BATCH_SIZE)):
        for j in ti.static(range(3)):
            input_states[t, 0, bs, j] = target_centers[bs][j]    
            
def initialize():
    fill_target_centers(current_data_offset, training_data)
    fill_input_states(current_data_offset)
    initialize_fluid_particle()
    initialize_dists()
    initialize_target_particle(0, F_pos, N_target, current_data_offset)
    fc1.clear()
    fc2.clear()

if __name__ == "__main__":    
    opt_iters = 7
    init_start()

    checkpointer = checkpointing.gradient_checkpoint(steps, CHECKPOINTS)
    checkpointer.register_loss(loss)
    checkpointer.register_constant(1, (BATCH_SIZE,), target_centers)
    checkpointer.register_constant(1, (BATCH_SIZE,), min_dist)
    checkpointer.register_constant(1, (BATCH_SIZE,), max_dist)
    checkpointer.register_constant(1, (BATCH_SIZE,), max_height)
    checkpointer.register_constant(1, (BATCH_SIZE,), max_left)
    checkpointer.register_constant(1, (BATCH_SIZE,), max_right)
    checkpointer.register_constant(1, (2,), boundary_box)
    checkpointer.register_constant(1, (2,), spawn_box)
    checkpointer.register_constant(1, (2,), target_box)
    checkpointer.register_constant(1, (particle_num,), material)
    checkpointer.register_constant(1, (particle_num,), col)
    checkpointer.register_evolving(3, (model_num, BATCH_SIZE, n_input), input_states, scalar)
    checkpointer.register_evolving(1, (BATCH_SIZE,), F_jet_force, vec)
    checkpointer.register_evolving(2, (BATCH_SIZE, int(particle_num)), F_pos, vec)
    checkpointer.register_evolving(2, (BATCH_SIZE, int(particle_num)), F_vel, vec)
    checkpointer.register_evolving(2, (BATCH_SIZE, int(particle_num)), F_acc, vec)
    checkpointer.register_evolving(2, (BATCH_SIZE, int(particle_num)), den, scalar)
    checkpointer.register_evolving(2, (BATCH_SIZE, int(particle_num)), pre, scalar)
    checkpointer.register_initial(4, (steps, model_num, BATCH_SIZE, n_hidden), fc1.hidden)
    checkpointer.register_initial(4, (steps, model_num, BATCH_SIZE, n_output), fc1.output)
    checkpointer.register_initial(2, (model_num, n_hidden), fc1.bias1)
    checkpointer.register_initial(3, (model_num, n_hidden, n_input), fc1.weights1)
    checkpointer.register_initial(4, (steps, model_num, BATCH_SIZE, n_hidden), fc2.hidden)
    checkpointer.register_initial(4, (steps, model_num, BATCH_SIZE, n_output_act), fc2.output)
    checkpointer.register_initial(2, (model_num, n_hidden), fc2.bias1)
    checkpointer.register_initial(3, (model_num, n_hidden, n_output), fc2.weights1)
    checkpointer.allocate()
    
    checkpointer.add_initialize_no_grad(initialize)
    checkpointer.add_step(initialize_density)
    checkpointer.add_step(update_density)
    checkpointer.add_step(update_pressure)
    checkpointer.add_step(fc1.forward1)
    checkpointer.add_step(fc2.forward2)
    checkpointer.add_step(controller_output)
    checkpointer.add_step(apply_force)
    checkpointer.add_step(update_force)
    checkpointer.add_step(advance)
    checkpointer.add_step(boundary_handle)
    checkpointer.add_step(compute_dist)
    checkpointer.add_loss_func(compute_loss)
    
    fc1.weights_init()
    fc2.weights_init()
    NNs = [fc1, fc2]
    parameters = []
    for layer in NNs:
        parameters.extend(layer.parameters())
    optimizer = SGD(params=parameters, lr=learning_rate)
    boundary_box.from_numpy(boundary_box_np)
    spawn_box.from_numpy(spawn_box_np)
    target_box.from_numpy(target_box_np)
    
    for opt_iter in range(opt_iters):
        for current_data_offset in range(0, training_sample_num, BATCH_SIZE):
            checkpointer.train_iter()
            optimizer.step()
            print(f"current opt progress: {current_data_offset + BATCH_SIZE}/{training_sample_num}, loss: {loss[None]}")
        
#0.9400758147239685