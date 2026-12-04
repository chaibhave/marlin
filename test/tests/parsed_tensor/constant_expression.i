#
# A ParsedCompute expression with no coordinate or input dependence (here the constant 2)
# evaluates to a 0-dimensional tensor. In real-space mode it must fill every cell, so that
# int c = 2 xmax ymax = 40.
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
  [c]
  []
[]

[TensorComputes]
  [Initialize]
    [c_ic]
      type = ParsedCompute
      buffer = c
      expression = '2'
    []
  []
[]

[Postprocessors]
  [int_c]
    type = TensorIntegralPostprocessor
    buffer = c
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
