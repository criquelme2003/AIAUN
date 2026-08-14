
#include <iostream>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <cublas_v2.h>
#include "attention.cu"

#define M 3
#define N 3

int main()
{

  size_t s = sizeof(float) * N * M;
  rmm::mr::managed_memory_resource mr;  
  rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  rmm::device_buffer A(s, stream, mr);

  float *a_data = (float *)A.data();
  for (int i = 0; i < N * M; i++)
  {
    a_data[i] = i;
  }

  rmm::device_buffer B(A, stream, mr);
  rmm::cuda_stream_default.synchronize();

  scaled_dot_product_attention<float>(A, B, M, N, M,mr);
}