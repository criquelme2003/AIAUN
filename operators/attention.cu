#include <iostream>
#include <cublas_v2.h>
#include <rmm/device_buffer.hpp>

template <typename data_type>
void scaled_dot_product_attention(const rmm::device_buffer &Q, const rmm::device_buffer &K, const int m, const int n, const int k,rmm::mr::managed_memory_resource &mr)
{

  cublasStatus_t status;
  cublasHandle_t cublasHandle;

  rmm::cuda_stream_view stream_view = Q.stream();

  stream_view.synchronize();

  status = cublasCreate(&cublasHandle);
  status = cublasSetStream(cublasHandle, stream_view.value());

  rmm::device_buffer scores(sizeof(data_type) * m * n, stream_view, mr);

  data_type alpha = 1.0;
  data_type beta = 0;

  status = cublasSgemm(
      cublasHandle,
      CUBLAS_OP_T, CUBLAS_OP_,
      m, n, k,
      &alpha,
      (data_type *)Q.data(), m,
      (data_type *)K.data(), k,
      &beta,
      (data_type *)scores.data(), m);

  stream_view.synchronize();
  data_type *c = (data_type *)scores.data();

  for (int idx = 0; idx < n * m; idx++)
  {
    int i = idx / n;
    int j = idx % n;

    std::cout << c[j * m + i] << "\t";
    if (j == n - 1)
      std::cout << std::endl;
  }
}