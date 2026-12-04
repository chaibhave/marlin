#
# A ParsedCompute expression that depends on only some of the coordinates evaluates to a
# broadcast shape (e.g. [nx, 1] for x in 2D). In real-space mode it must still fill every cell:
# here ax = x and ay = y are compared against the same fields written with both coordinates
# (x + y - y, x - x + y), which evaluate on the full grid. The integrals of the differences are
# zero, int ax = xmax^2 ymax / 2 = 50 and int ay = xmax ymax^2 / 2 = 40. The 5-point Laplacian
# of ax gives every buffer two ghost layers, so the owned cells are filled and the ghost layers
# added on top.
#

[Domain]
  dim = 2
  nx = 5
  ny = 4
  xmax = 5
  ymax = 4
  parallel_mode = REAL_SPACE
[]

[TensorBuffers]
  [ax]
  []
  [ay]
  []
  [diff_x]
  []
  [diff_y]
  []
  [lap_ax]
  []
[]

[TensorComputes]
  [Initialize]
    [ax_ic]
      type = ParsedCompute
      buffer = ax
      expression = 'x'
      extra_symbols = true
    []
    [ay_ic]
      type = ParsedCompute
      buffer = ay
      expression = 'y'
      extra_symbols = true
    []
    [diff_x_ic]
      type = ParsedCompute
      buffer = diff_x
      expression = 'abs(ax - (x + y - y))'
      inputs = ax
      extra_symbols = true
    []
    [diff_y_ic]
      type = ParsedCompute
      buffer = diff_y
      expression = 'abs(ay - (x - x + y))'
      inputs = ay
      extra_symbols = true
    []
  []
  [BCs]
    [ax_left]
      type = TensorNeumannBC
      variable = ax
      boundary = left
    []
    [ax_right]
      type = TensorNeumannBC
      variable = ax
      boundary = right
    []
    [ax_bottom]
      type = TensorNeumannBC
      variable = ax
      boundary = bottom
    []
    [ax_top]
      type = TensorNeumannBC
      variable = ax
      boundary = top
    []
  []
  [Postprocess]
    [lap_ax_compute]
      type = FiniteDifferenceLaplacian
      buffer = lap_ax
      input = ax
      stencil_width = 5
    []
  []
[]

[Postprocessors]
  [int_ax]
    type = TensorIntegralPostprocessor
    buffer = ax
    execute_on = INITIAL
  []
  [int_ay]
    type = TensorIntegralPostprocessor
    buffer = ay
    execute_on = INITIAL
  []
  [int_diff_x]
    type = TensorIntegralPostprocessor
    buffer = diff_x
    execute_on = INITIAL
  []
  [int_diff_y]
    type = TensorIntegralPostprocessor
    buffer = diff_y
    execute_on = INITIAL
  []
[]

[Problem]
  type = TensorProblem
[]

[Executioner]
  type = Transient
  num_steps = 0
[]

[Outputs]
  csv = true
  execute_on = INITIAL
[]
