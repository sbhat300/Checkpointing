import taichi as ti

INT_MAX = 2147483647
real = ti.f64
scalar = lambda: ti.field(dtype=real)
scalar_int = lambda: ti.field(dtype=ti.i32)
vec2 = lambda: ti.Vector.field(2, dtype=real)
vec3 = lambda: ti.Vector.field(3, dtype=real)

@ti.data_oriented
class gradient_checkpoint:
    def __init__(self, ITERATIONS: int, CHECKPOINTS: int):
        self.ITERATIONS = ITERATIONS
        self.CHECKPOINTS = CHECKPOINTS
        assert ITERATIONS % CHECKPOINTS == 0, 'SUBDIVISIONS SHOULD NOT BE A DECIMAL'
        self.SUB_ITERATIONS = int(ITERATIONS / CHECKPOINTS)
        self.field_data = {}
        self.constant_data = {}
        self.initial_conditions = {}
        self.checkpoints = {}
        
        self.initialize = None
        self.initialize_copy = None
        self.initialize_no_grad = None
        self.loss_func = None
        self.step = []
        self.counter = 0
        
        self.field_labels = [ti.i, ti.ij, ti.ijk, ti.ijkl]
        self.constant_labels = [ti.i, ti.i, ti.ij, ti.ijk]
                
    def register_evolving(self, ndim: int, dims: tuple, field, dtype):
        self.field_data[self.counter] = {'ndim': ndim, 'dims': dims, 'field': field}
        self.checkpoints[self.counter] = dtype()
        self.counter += 1
        
    def register_constant(self, ndim: int, dims: tuple, field):
        self.constant_data[self.counter] = {'ndim': ndim, 'dims': dims, 'field': field}
        self.counter += 1
        
    def register_initial(self, ndim: int, dims: tuple, field):
        self.initial_conditions[self.counter] = {'ndim': ndim, 'dims': dims, 'field': field}
        self.counter += 1
    
    def register_loss(self, field):
        self.loss = field
        
    def add_initialize(self, func):
        if self.initialize == None:
            self.initialize = [func]
        else:
            self.initialize.append(func)
            
    def add_initialize_copy(self, func):
        if self.initialize_copy == None:
            self.initialize_copy = [func]
        else:
            self.initialize_copy.append(func)
            
    def add_initialize_no_grad(self, func):
        self.initialize_no_grad = func
    
    def add_step(self, func):
        self.step.append(func)
        
    def add_loss_func(self, func):
        self.loss_func = func
    
    def allocate(self):
        ti.root.place(self.loss, self.loss.grad)
        
        for key in self.field_data:
            dims = [self.SUB_ITERATIONS + 1]
            dims_cp = [self.CHECKPOINTS + 1]
            for i in range(self.field_data[key]['ndim']):
                dims.append(self.field_data[key]['dims'][i])
                dims_cp.append(self.field_data[key]['dims'][i])
            ti.root.dense(self.field_labels[self.field_data[key]['ndim']], tuple(dims)).place(self.field_data[key]['field'], self.field_data[key]['field'].grad)
            ti.root.dense(self.field_labels[self.field_data[key]['ndim']], tuple(dims_cp)).place(self.checkpoints[key], self.checkpoints[key].grad)
            
        for key in self.constant_data:
            dims = []
            for i in range(self.constant_data[key]['ndim']):
                dims.append(self.constant_data[key]['dims'][i])
                
            if self.constant_data[key]['ndim'] == 0:
                ti.root.place(self.constant_data[key]['field'], self.constant_data[key]['field'].grad)
            else:
                ti.root.dense(self.constant_labels[self.constant_data[key]['ndim']], tuple(dims)).place(self.constant_data[key]['field'], self.constant_data[key]['field'].grad)
        for key in self.initial_conditions:
            dims = []
            for i in range(self.initial_conditions[key]['ndim']):
                dims.append(self.initial_conditions[key]['dims'][i])
                
            if self.initial_conditions[key]['ndim'] == 0:
                ti.root.place(self.initial_conditions[key]['field'], self.initial_conditions[key]['field'].grad)
            else:
                ti.root.dense(self.constant_labels[self.initial_conditions[key]['ndim']], tuple(dims)).place(self.initial_conditions[key]['field'], self.initial_conditions[key]['field'].grad)

    @ti.kernel
    def loadS1D(self, field: ti.template(), cp: ti.template(), s: int, i: int):
        for x in ti.ndrange(i):
            field[0, x] = cp[s, x]
            
    @ti.kernel
    def loadS2D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int):
        for x, y in ti.ndrange(i, j):
            field[0, x, y] = cp[s, x, y]
    
    @ti.kernel
    def loadS3D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            field[0, x, y, z] = cp[s, x, y, z]
    
    def load_state(self, s: int):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.field_data[key]['field'][0] = self.checkpoints[key][s]
            elif dims == 1:
                self.loadS1D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0])
            elif dims == 2:
                self.loadS2D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.loadS3D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
     
    @ti.kernel       
    def saveS1D(self, field: ti.template(), cp: ti.template(), s: int, i: int):
        for x in ti.ndrange(i):
            cp[s, x] = field[self.SUB_ITERATIONS, x]
            
    @ti.kernel       
    def saveS2D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int):
        for x, y in ti.ndrange(i, j):
            cp[s, x, y] = field[self.SUB_ITERATIONS, x, y]
            
    @ti.kernel       
    def saveS3D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            cp[s, x, y, z] = field[self.SUB_ITERATIONS, x, y, z]
    
    def save_state(self, s: int):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.checkpoints[key][s] = self.field_data[key]['field'][self.SUB_ITERATIONS]
            elif dims == 1:
                self.saveS1D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0])
            elif dims == 2:
                self.saveS2D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.saveS3D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
    
    @ti.kernel
    def loadG1D(self, field: ti.template(), cp: ti.template(), s: int, i: int):
        for x in ti.ndrange(i):
            field.grad[self.SUB_ITERATIONS, x] = cp.grad[s, x]
    
    @ti.kernel
    def loadG2D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int):
        for x, y in ti.ndrange(i, j):
            field.grad[self.SUB_ITERATIONS, x, y] = cp.grad[s, x, y]
            
    @ti.kernel
    def loadG3D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            field.grad[self.SUB_ITERATIONS, x, y, z] = cp.grad[s, x, y, z]
    
    def load_grad(self, s: int):
        SUB_ITERATIONS = self.SUB_ITERATIONS
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.field_data[key]['field'].grad[SUB_ITERATIONS] = self.checkpoints[key].grad[s]
            elif dims == 1:
                self.loadG1D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0])
            elif dims == 2:
                self.loadG2D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.loadG3D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
                            
    @ti.kernel
    def saveG1D(self, field: ti.template(), cp: ti.template(), s: int, i: int):
        for x in ti.ndrange(i):
            cp.grad[s, x] = field.grad[0, x]
            
    @ti.kernel
    def saveG2D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int):
        for x, y in ti.ndrange(i, j):
            cp.grad[s, x, y] = field.grad[0, x, y]
            
    @ti.kernel
    def saveG3D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            cp.grad[s, x, y, z] = field.grad[0, x, y, z]
                            
    def save_grad(self, s: int):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.checkpoints[key].grad[s] = self.field_data[key]['field'].grad[0]
            elif dims == 1:
                self.saveG1D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0])
            elif dims == 2:
                self.saveG2D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.saveG3D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
                            
    @ti.kernel
    def saveLG1D(self, field: ti.template(), cp: ti.template(), i: int):
        for x in ti.ndrange(i):
            cp.grad[self.CHECKPOINTS, x] = field.grad[self.SUB_ITERATIONS, x]
            
    @ti.kernel
    def saveLG2D(self, field: ti.template(), cp: ti.template(), i: int, j: int):
        for x, y in ti.ndrange(i, j):
            cp.grad[self.CHECKPOINTS, x, y] = field.grad[self.SUB_ITERATIONS, x, y]
    
    @ti.kernel
    def saveLG3D(self, field: ti.template(), cp: ti.template(), i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            cp.grad[self.CHECKPOINTS, x, y, z] = field.grad[self.SUB_ITERATIONS, x, y, z]
                
    def save_last_grads(self):
        SUB_ITERATIONS = self.SUB_ITERATIONS
        CHECKPOINTS = self.CHECKPOINTS
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.checkpoints[key].grad[CHECKPOINTS] = self.field_data[key]['field'].grad[SUB_ITERATIONS]
            elif dims == 1:
                self.saveLG1D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0])
            elif dims == 2:
                self.saveLG2D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.saveLG3D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
            
    @ti.kernel
    def reset_field(self, field: ti.template()):
        for I in ti.grouped(field):
            if I[0] == 0:
                continue
            field[I] = 0
            field.grad[I] = 0
            
    @ti.kernel
    def reset_field_state(self, field: ti.template()):
        for I in ti.grouped(field):
            field[I] = 0
            
    @ti.kernel
    def reset_field_grad(self, field: ti.template()):
        for I in ti.grouped(field):
            field.grad[I] = 0
            
    def reset(self):
        for key in self.field_data:
            self.reset_field(self.field_data[key]['field'])
            self.reset_field(self.checkpoints[key])
        for key in self.constant_data:
            self.reset_field_grad(self.constant_data[key]['field'])
        for key in self.initial_conditions:
            self.reset_field_grad(self.initial_conditions[key]['field'])
        self.loss[None] = 0
        self.loss.grad[None] = 0
        
    def reset_sim(self):
        for key in self.field_data:
            self.reset_field_state(self.field_data[key]['field'])
            
    def reset_grads(self):
        for key in self.field_data:
            self.reset_field_grad(self.field_data[key]['field'])
            
    @ti.kernel
    def copy0D(self, field: ti.template(), cp: ti.template()):
        cp[0] = field[0]
        
    @ti.kernel
    def copy1D(self, field: ti.template(), cp: ti.template(), i: int):
        for x in ti.ndrange(i):
            cp[0, x] = field[0, x]
            
    @ti.kernel
    def copy2D(self, field: ti.template(), cp: ti.template(), i: int, j: int):
        for x, y in ti.ndrange(i, j):
            cp[0, x, y] = field[0, x, y]
            
    @ti.kernel
    def copy3D(self, field: ti.template(), cp: ti.template(), i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            cp[0, x, y, z] = field[0, x, y, z]
            
    def copy_initials(self):
        for key in self.field_data:
            if self.field_data[key]['ndim'] == 0:
                self.copy0D(self.field_data[key]['field'], self.checkpoints[key])
            if self.field_data[key]['ndim'] == 1:
                self.copy1D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0])
            if self.field_data[key]['ndim'] == 2:
                self.copy2D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            if self.field_data[key]['ndim'] == 3:
                self.copy3D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
    
    @ti.ad.grad_replaced
    def substep(self, s: int):
        self.reset_sim()
        self.load_state(s)
        
        for times in range(1, self.SUB_ITERATIONS + 1):
            for i in range(len(self.step)):
                self.step[i](times, self.SUB_ITERATIONS * s + times)
                
        self.save_state(s + 1)
        
    @ti.ad.grad_for(substep)
    def substep_grad(self, s: int):
        self.reset_sim()
        self.reset_grads()
        self.load_state(s)
        
        for times in range(1, self.SUB_ITERATIONS + 1):
            for i in range(len(self.step)):
                self.step[i](times, self.SUB_ITERATIONS * s + times)
                
        self.load_grad(s + 1)
        
        for times in range(self.SUB_ITERATIONS, 0, -1):
            for i in range(len(self.step) - 1, -1, -1):
                self.step[i].grad(times, self.SUB_ITERATIONS * s + times)                
                
        self.save_grad(s)
        
    def train_iter(self):
        self.reset()
        if self.initialize_no_grad != None:
            self.initialize_no_grad()
        if self.initialize != None:
            for i in self.initialize:
                i()
        self.copy_initials()
        for s in range(self.CHECKPOINTS):
            self.substep(s)
        with ti.ad.Tape(loss=self.loss):
            self.loss_func()
        self.save_last_grads()
        for s in range(self.CHECKPOINTS - 1, -1, -1):
            self.substep.grad(self, s)
        if(self.initialize != None):
            for i in range(len(self.initialize) - 1, -1, -1):
                self.initialize[i].grad()
                
@ti.data_oriented
class dynamic_checkpoint:
    @ti.dataclass
    class Checkpoint:
        level: ti.i32
        time_step: ti.i32
        index: ti.i32
        
        @ti.func
        def reset(self):
            self.level = 0
            self.time_step = 0
            self.index = 0
        
    def __init__(self, MAX_CHECKPOINTS):
        self.CHECKPOINTS = MAX_CHECKPOINTS
        self.checkpoint_data = self.Checkpoint.field()
        self.num_checkpoints = scalar_int()
        self.next_level = scalar_int()
        self.current_level = scalar_int()
        
        self.field_data = {}
        self.constant_data = {}
        self.initial_conditions = {}
        self.checkpoints = {}
        
        self.initialize = None
        self.initialize_copy = None
        self.loss_func = None
        self.initialize_no_grad = None
        self.evolve_reset_func = None
        self.step = []
        self.step_copy = []
        self.counter = 0
        self.initial_evolve_pos = -1
        
        self.init_cond_save = None
        
        self.field_labels = [ti.i, ti.ij, ti.ijk, ti.ijkl]
        self.constant_labels = [ti.i, ti.i, ti.ij, ti.ijk]
        
        self.global_iteration = 0
        
        self.went = False
        self.copy_initial_values = None
        
    def register_evolving(self, ndim: int, dims: tuple, field, dtype):
        if self.initial_evolve_pos == -1:
            self.initial_evolve_pos = self.counter
        self.field_data[self.counter] = {'ndim': ndim, 'dims': dims, 'field': field, 'type': dtype}
        if self.counter not in self.checkpoints:
            self.checkpoints[self.counter] = dtype()
        self.counter += 1
        
    def register_constant(self, ndim: int, dims: tuple, field, dtype):
        self.constant_data[self.counter] = {'ndim': ndim, 'dims': dims, 'field': field, 'type': dtype}
        self.counter += 1
        
    def register_initial(self, ndim: int, dims: tuple, field, dtype):
        self.initial_conditions[self.counter] = {'ndim': ndim, 'dims': dims, 'field': field, 'type': dtype}
        self.counter += 1
    
    def register_loss(self, field):
        self.loss = field
        
    def add_initialize(self, func):
        if self.initialize == None:
            self.initialize = [func]
        else:
            self.initialize.append(func)
            
    def add_initialize_copy(self, func):
        if self.initialize_copy == None:
            self.initialize_copy = [func]
        else:
            self.initialize_copy.append(func)
    
    def add_initialize_no_grad(self, func):
        self.initialize_no_grad = func
    
    def add_step(self, func):
        self.step.append(func)
    
    def add_step_copy(self, func):
        self.step_copy.append(func)
        
    def add_loss_func(self, func):
        self.loss_func = func
        
    def add_evolve_reset_func(self, func):
        self.evolve_reset_func = func
        
    def add_initial_copy_func(self, func):
        self.copy_initial_values = func
        
    @ti.kernel
    def fill_cp_data(self):
        for i in ti.ndrange(self.CHECKPOINTS + 1):
            self.checkpoint_data[i].index = i
        
    def allocate_fwd(self):
        ti.root.place(self.loss, self.loss.grad)
        
        ti.root.place(self.num_checkpoints)
        ti.root.place(self.next_level)
        ti.root.place(self.current_level)
        
        for key in self.field_data:
            dims = [2]
            dims_cp = [self.CHECKPOINTS + 1]
            for i in range(self.field_data[key]['ndim']):
                dims.append(self.field_data[key]['dims'][i])
                dims_cp.append(self.field_data[key]['dims'][i])
            ti.root.dense(self.field_labels[self.field_data[key]['ndim']], tuple(dims)).place(self.field_data[key]['field'], self.field_data[key]['field'].grad)
            ti.root.dense(self.field_labels[self.field_data[key]['ndim']], tuple(dims_cp)).place(self.checkpoints[key], self.checkpoints[key].grad)
        
        ti.root.dense(ti.i, self.CHECKPOINTS + 1).place(self.checkpoint_data)
        self.fill_cp_data()
        
        for key in self.constant_data:
            dims = []
            for i in range(self.constant_data[key]['ndim']):
                dims.append(self.constant_data[key]['dims'][i])
            if self.constant_data[key]['ndim'] == 0:
                ti.root.place(self.constant_data[key]['field'], self.constant_data[key]['field'].grad)
            else:
                ti.root.dense(self.constant_labels[self.constant_data[key]['ndim']], tuple(dims)).place(self.constant_data[key]['field'], self.constant_data[key]['field'].grad)
                
        for key in self.initial_conditions:
            dims = []
            for i in range(self.initial_conditions[key]['ndim']):
                dims.append(self.initial_conditions[key]['dims'][i])
                
            if self.initial_conditions[key]['ndim'] == 0:
                ti.root.place(self.initial_conditions[key]['field'], self.initial_conditions[key]['field'].grad)
            else:
                ti.root.dense(self.constant_labels[self.initial_conditions[key]['ndim']], tuple(dims)).place(self.initial_conditions[key]['field'], self.initial_conditions[key]['field'].grad)
    
    @ti.kernel
    def reset_field(self, field: ti.template()):
        for I in ti.grouped(field):
            field[I] = 0
            field.grad[I] = 0
    
    @ti.kernel
    def reset_field_grad(self, field: ti.template()):
        for I in ti.grouped(field):
            field.grad[I] = 0
    
    def reset_fwd(self):
        self.loss[None] = 0
        self.loss.grad[None] = 0
        for key in self.field_data:
            self.reset_field(self.field_data[key]['field'])
            self.reset_field(self.checkpoints[key])
        for key in self.constant_data:
            self.reset_field_grad(self.constant_data[key]['field'])
        for key in self.initial_conditions:
            self.reset_field_grad(self.initial_conditions[key]['field'])
            
        self.checkpoint_data[0].level = INT_MAX
        self.num_checkpoints[None] = 1
        self.next_level[None] = 0
        self.current_level[None] = INT_MAX
        
    @ti.kernel
    def copyFwd1D(self, field: ti.template(), i: int):
        for x in ti.ndrange(i):
            field[0, x] = field[1, x]
            field[1, x] = 0
    
    @ti.kernel
    def copyFwd2D(self, field: ti.template(), i: int, j: int):
        for x, y in ti.ndrange(i, j):
            field[0, x, y] = field[1, x, y]
            field[1, x, y] = 0
            
    @ti.kernel
    def copyFwd3D(self, field: ti.template(), i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            field[0, x, y, z] = field[1, x, y, z]
            field[1, x, y, z] = 0
            
    @ti.kernel
    def copyFwdZero0D(self, field: ti.template()):
        field[1] = 0
        
    def load_state_fwd(self):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.field_data[key]['field'][0] = self.field_data[key]['field'][1]
                self.copyFwdZero0D(self.field_data[key]['field'])
            elif dims == 1:
                self.copyFwd1D(self.field_data[key]['field'], self.field_data[key]['dims'][0])
            elif dims == 2:
                self.copyFwd2D(self.field_data[key]['field'], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.copyFwd3D(self.field_data[key]['field'], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
        
    @ti.kernel       
    def saveS1D(self, field: ti.template(), cp: ti.template(), i: int, pos: int):
        for x in ti.ndrange(i):
            cp[pos, x] = field[1, x]
            
    @ti.kernel       
    def saveS2D(self, field: ti.template(), cp: ti.template(), i: int, j: int, pos: int):
        for x, y in ti.ndrange(i, j):
            cp[pos, x, y] = field[1, x, y]
            
    @ti.kernel
    def saveS3D(self, field: ti.template(), cp: ti.template(), i: int, j: int, k: int, pos: int):
        for x, y, z in ti.ndrange(i, j, k):
            cp[pos, x, y, z] = field[1, x, y, z]
    
    def save_state(self, pos: int):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.checkpoints[key][pos] = self.field_data[key]['field'][1]
            elif dims == 1:
                self.saveS1D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], pos)
            elif dims == 2:
                self.saveS2D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], pos)
            elif dims == 3:
                self.saveS3D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2], pos) 
    
    @ti.kernel       
    def saveSI1D(self, field: ti.template(), cp: ti.template(), i: int):
        for x in ti.ndrange(i):
            cp[0, x] = field[0, x]
            
    @ti.kernel       
    def saveSI2D(self, field: ti.template(), cp: ti.template(), i: int, j: int):
        for x, y in ti.ndrange(i, j):
            cp[0, x, y] = field[0, x, y]
            
    @ti.kernel
    def saveSI3D(self, field: ti.template(), cp: ti.template(), i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            cp[0, x, y, z] = field[0, x, y, z]
    
    def save_initial_state(self):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.checkpoints[key][0] = self.field_data[key]['field'][0]
            elif dims == 1:
                self.saveSI1D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0])
            elif dims == 2:
                self.saveSI2D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.saveSI3D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
    
    @ti.kernel
    def checkpoint_loop(self) -> int:
        time_step = -1
        d_ind = -1 
        for i, j in ti.ndrange(self.num_checkpoints[None], self.num_checkpoints[None]):
            if(self.checkpoint_data[i].level > self.checkpoint_data[j].level and
                self.checkpoint_data[i].time_step > self.checkpoint_data[j].time_step and
                self.checkpoint_data[j].time_step > time_step):
                time_step = self.checkpoint_data[j].time_step
                d_ind = j
        return d_ind
    
    def checkpoint_allocation(self):
        iter = self.global_iteration
        self.checkpoint_data[self.num_checkpoints[None]].level = self.next_level[None]
        self.checkpoint_data[self.num_checkpoints[None]].time_step = iter
        self.save_state(self.checkpoint_data[self.num_checkpoints[None]].index)
        self.current_level[None] = self.next_level[None]
        self.num_checkpoints[None] = self.num_checkpoints[None] + 1
        
        if self.num_checkpoints[None] <= self.CHECKPOINTS:
            self.next_level[None] = 0
        else:
            d_ind = self.checkpoint_loop()
            if d_ind != -1:
                ind = self.checkpoint_data[d_ind].index
                self.checkpoint_data[d_ind] = self.checkpoint_data[self.num_checkpoints[None] - 1]
                self.checkpoint_data[self.num_checkpoints[None] - 1].index = ind
                self.checkpoint_data[self.num_checkpoints[None] - 1].time_step = INT_MAX
                self.num_checkpoints[None] -= 1
                self.next_level[None] = 0
                
            else:
                self.num_checkpoints[None] -= 1
                self.next_level[None] = self.current_level[None] + 1
                
    @ti.func
    def swap(self, i, j):
        tmp = self.checkpoint_data[i]
        self.checkpoint_data[i] = self.checkpoint_data[j]
        self.checkpoint_data[j] = tmp
    
    @ti.kernel
    def partition(self, low: ti.i32, high: ti.i32) -> ti.i32:
        pivot = self.checkpoint_data[high].time_step
        i = low - 1
        for j in range(low, high):
            if self.checkpoint_data[j].time_step < pivot:
                i += 1
                self.swap(i, j)
        self.swap(i + 1, high)
        return i + 1
    
    def quicksort(self, low: ti.i32, high: ti.i32):
        if low < high:
            p = self.partition(low, high)
            self.quicksort(low, p - 1)
            self.quicksort(p + 1, high)
    
    def sort(self):
        self.quicksort(0, int(self.num_checkpoints[None]))
    
    def forward(self, end_cond):
        self.global_iteration = 1
        while(not end_cond()):
            if self.global_iteration != 1:
                self.load_state_fwd()
            for i in range(len(self.step)):
                self.step[i](1, self.global_iteration)
            self.checkpoint_allocation()
            self.global_iteration += 1

        self.sort()
        biggest_diff = 0
        for i in range(1, int(self.num_checkpoints[None])):
            biggest_diff = max(biggest_diff, self.checkpoint_data[i].time_step - self.checkpoint_data[i - 1].time_step)
        return biggest_diff + 1
    
    def reset_vars(self):
        self.field_data.clear()
        self.constant_data.clear()
        self.initial_conditions.clear()
        self.checkpoints.clear()
        self.counter = 0
        self.initial_evolve_pos = -1
    
    def create_vars(self):
        self.num_checkpoints = scalar_int()
        self.next_level = scalar_int()
        self.current_level = scalar_int()
        self.checkpoint_data = self.Checkpoint.field()
        
    def allocate_bkwd(self, biggest_diff: int):        
        for key in self.field_data:
            dims = [biggest_diff]
            for i in range(self.field_data[key]['ndim']):
                dims.append(self.field_data[key]['dims'][i])
            ti.root.dense(self.field_labels[self.field_data[key]['ndim']], tuple(dims)).place(self.field_data[key]['field'], self.field_data[key]['field'].grad)
    
    @ti.kernel
    def saveLG1D(self, field: ti.template(), cp: ti.template(), i: int):
        for x in ti.ndrange(i):
            cp.grad[self.checkpoint_data[self.CHECKPOINTS - 1].index, x] = field.grad[1, x]
            
    @ti.kernel
    def saveLG2D(self, field: ti.template(), cp: ti.template(), i: int, j: int):
        for x, y in ti.ndrange(i, j):
            cp.grad[self.checkpoint_data[self.CHECKPOINTS - 1].index, x, y] = field.grad[1, x, y]
    
    @ti.kernel
    def saveLG3D(self, field: ti.template(), cp: ti.template(), i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            cp.grad[self.checkpoint_data[self.CHECKPOINTS - 1].index, x, y, z] = field.grad[1, x, y, z]

    def save_last_grads(self):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.checkpoints[key].grad[self.checkpoint_data[self.CHECKPOINTS - 1].index] = self.field_data[key]['field'].grad[1]
            elif dims == 1:
                self.saveLG1D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0])
            elif dims == 2:
                self.saveLG2D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.saveLG3D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
    
    @ti.kernel
    def reset_field_state(self, field: ti.template()):
        for I in ti.grouped(field):
            field[I] = 0
    
    @ti.kernel
    def reset_field_grad(self, field: ti.template()):
        for I in ti.grouped(field):
            field.grad[I] = 0
    
    def reset_sim(self):
        for key in self.field_data:
            self.reset_field_state(self.field_data[key]['field'])
    
    @ti.kernel
    def loadS1D(self, field: ti.template(), cp: ti.template(), iter: int, i: int):
        for x in ti.ndrange(i):
            field[0, x] = cp[self.checkpoint_data[iter].index, x]
            
    @ti.kernel
    def loadS2D(self, field: ti.template(), cp: ti.template(), iter: int, i: int, j: int):
        for x, y in ti.ndrange(i, j):
            field[0, x, y] = cp[self.checkpoint_data[iter].index, x, y]
    
    @ti.kernel
    def loadS3D(self, field: ti.template(), cp: ti.template(), iter: int, i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            field[0, x, y, z] = cp[self.checkpoint_data[iter].index, x, y, z]
    
    def load_state_bkwd(self, iter: int):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.field_data[key]['field'][0] = self.checkpoints[key][self.checkpoint_data[iter].index]
            elif dims == 1:
                self.loadS1D(self.field_data[key]['field'], self.checkpoints[key], iter, self.field_data[key]['dims'][0])
            elif dims == 2:
                self.loadS2D(self.field_data[key]['field'], self.checkpoints[key], iter, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.loadS3D(self.field_data[key]['field'], self.checkpoints[key], iter, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
    
    @ti.kernel
    def loadG1D(self, field: ti.template(), cp: ti.template(), s: int, i: int, sim_len: int):
        for x in ti.ndrange(i):
            field.grad[sim_len, x] = cp.grad[self.checkpoint_data[s].index, x]
    
    @ti.kernel
    def loadG2D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int, sim_len: int):
        for x, y in ti.ndrange(i, j):
            field.grad[sim_len, x, y] = cp.grad[self.checkpoint_data[s].index, x, y]
            
    @ti.kernel
    def loadG3D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int, k: int, sim_len: int):
        for x, y, z in ti.ndrange(i, j, k):
            field.grad[sim_len, x, y, z] = cp.grad[self.checkpoint_data[s].index, x, y, z]
    
    def load_grad(self, s: int, sim_len: int):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.field_data[key]['field'].grad[sim_len] = self.checkpoints[key].grad[self.checkpoint_data[s].index]
            elif dims == 1:
                self.loadG1D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], sim_len)
            elif dims == 2:
                self.loadG2D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], sim_len)
            elif dims == 3:
                self.loadG3D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2], sim_len)
    
    @ti.kernel
    def loadGI1D(self, field: ti.template(), cp: ti.template(), i: int):
        for x in ti.ndrange(i):
            field.grad[0, x] = cp.grad[self.checkpoint_data[0].index, x]
    
    @ti.kernel
    def loadGI2D(self, field: ti.template(), cp: ti.template(), i: int, j: int):
        for x, y in ti.ndrange(i, j):
            field.grad[0, x, y] = cp.grad[self.checkpoint_data[0].index, x, y]
            
    @ti.kernel
    def loadGI3D(self, field: ti.template(), cp: ti.template(), i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            field.grad[0, x, y, z] = cp.grad[self.checkpoint_data[0].index, x, y, z]
    
    def load_initial_grads(self):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.field_data[key]['field'].grad[0] = self.checkpoints[key].grad[self.checkpoint_data[0].index]
            elif dims == 1:
                self.loadGI1D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0])
            elif dims == 2:
                self.loadGI2D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.loadGI3D(self.field_data[key]['field'], self.checkpoints[key], self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
    
    @ti.kernel
    def saveG1D(self, field: ti.template(), cp: ti.template(), s: int, i: int):
        for x in ti.ndrange(i):
            cp.grad[self.checkpoint_data[s].index, x] = field.grad[0, x]
            
    @ti.kernel
    def saveG2D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int):
        for x, y in ti.ndrange(i, j):
            cp.grad[self.checkpoint_data[s].index, x, y] = field.grad[0, x, y]
            
    @ti.kernel
    def saveG3D(self, field: ti.template(), cp: ti.template(), s: int, i: int, j: int, k: int):
        for x, y, z in ti.ndrange(i, j, k):
            cp.grad[self.checkpoint_data[s].index, x, y, z] = field.grad[0, x, y, z]
    
    def save_grad(self, s: int):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.checkpoints[key].grad[self.checkpoint_data[s].index] = self.field_data[key]['field'].grad[0]
            elif dims == 1:
                self.saveG1D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0])
            elif dims == 2:
                self.saveG2D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.saveG3D(self.field_data[key]['field'], self.checkpoints[key], s, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
    
    @ti.kernel
    def resetG0D(self, field: ti.template(), biggest_diff: int):
        for i in ti.ndrange(biggest_diff):
            field.grad[i] = 0
            
    @ti.kernel
    def resetG1D(self, field: ti.template(), biggest_diff: int, i: int):
        for t, x in ti.ndrange(biggest_diff, i):
            field.grad[t, x] = 0
            
    @ti.kernel
    def resetG2D(self, field: ti.template(), biggest_diff: int, i: int, j: int):
        for t, x, y in ti.ndrange(biggest_diff, i, j):
            field.grad[t, x, y] = 0
    
    @ti.kernel
    def resetG3D(self, field: ti.template(), biggest_diff: int, i: int, j: int, k: int):
        for t, x, y, z in ti.ndrange(biggest_diff, i, j, k):
            field.grad[t, x, y, z] = 0
    
    def reset_grads(self, biggest_diff: int):
        for key in self.field_data:
            dims = self.field_data[key]['ndim']
            if dims == 0:
                self.resetG0D(self.field_data[key]['field'], biggest_diff)
            elif dims == 1:
                self.resetG1D(self.field_data[key]['field'], biggest_diff, self.field_data[key]['dims'][0])
            elif dims == 2:
                self.resetG2D(self.field_data[key]['field'], biggest_diff, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1])
            elif dims == 3:
                self.resetG3D(self.field_data[key]['field'], biggest_diff, self.field_data[key]['dims'][0], self.field_data[key]['dims'][1], self.field_data[key]['dims'][2])
    
    def backward(self, iter: int):
        self.reset_sim()
        self.load_state_bkwd(iter)
        self.global_iteration = self.checkpoint_data[iter].time_step + 1
        sim_len = self.checkpoint_data[iter + 1].time_step - self.checkpoint_data[iter].time_step
        for times in range(1, sim_len + 1):
            for i in range(len(self.step)):
                self.step_copy[i](times, self.global_iteration)
            self.global_iteration += 1
                
        self.load_grad(iter + 1, sim_len)
        self.global_iteration -= 1
        
        for times in range(sim_len, 0, -1):
            for i in range(len(self.step) - 1, -1, -1):
                self.step_copy[i].grad(times, self.global_iteration)
            self.global_iteration -= 1
                
        self.save_grad(iter)
        self.reset_grads(sim_len + 1)
    
    def train_iter(self, end_cond):
        ti.reset()
        ti.init(default_fp=real)
        
        self.create_vars()
        
        self.allocate_fwd()
        self.reset_fwd()
        
        self.initialize_no_grad()
        
        self.copy_initial_values()
                
        if(self.initialize != None):
            for i in self.initialize:
                i()
                
        self.save_initial_state()

        biggest_diff = self.forward(end_cond)
        
        with ti.ad.Tape(loss=self.loss):
            self.loss_func()
            
        self.save_last_grads()
        
        self.field_data.clear()
        self.counter = self.initial_evolve_pos
        self.evolve_reset_func()
        self.allocate_bkwd(biggest_diff)
        
        for i in range(self.CHECKPOINTS - 2, -1, -1):
            self.backward(i)
        
        self.load_initial_grads()
        
        if self.initialize_copy != None:
            for i in range(len(self.initialize_copy) - 1, -1, -1):
                self.initialize_copy[i].grad()
                    
        self.reset_vars()
        self.went = True               
        
    def debug_print_cp(self):
        for i in range(self.CHECKPOINTS + 1):
            print(f'CHECKPOINT {i}\ntimestep:{self.checkpoint_data[i].time_step}')
            print(f'index:{self.checkpoint_data[i].index}')
            # for key in self.field_data:
            #     print(f'{key}: {self.checkpoints[key][self.checkpoint_data[i].index]}')
            print('\n')