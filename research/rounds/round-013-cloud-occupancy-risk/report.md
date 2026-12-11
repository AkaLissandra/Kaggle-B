# Vòng 013 · Dự báo vùng còn người sau khi V1 nới dải nhiệt

**Dừng tại kiểm tra nhãn.** Cả bốn ca train đều cho thấy vùng đã trống ở mọi lượt mà V1 nới dải nhiệt và nhiệt độ đang sát hoặc ngoài biên tiện nghi. [Kiểm tra nhãn](label-audit.json) · [Quyết định](decision.json)

| Ca train | Bước mô phỏng | Lượt vùng đủ điều kiện | Lượt còn người |
| --- | ---: | ---: | ---: |
| Building 4, denver_2 | 4.320 | 5.158 | 0 |
| Building 4, singapore_3 | 4.320 | 7.305 | 0 |
| Building 5, fairbanks_5 | 4.320 | 2.641 | 0 |
| Building 5, phoenix_1 | 4.320 | 989 | 0 |
| Tổng | 17.280 | 16.093 | 0 |

Fit logistic yêu cầu có hai lớp nhãn. Vòng đóng `inconclusive`; không có trọng số, điểm điều khiển ghép cặp hoặc điểm Kaggle. Điều kiện quan sát chỉ bao phủ bốn ca train, nên kết quả này không ước lượng độ đúng của V1 ở ngoài các ca đó. [Thiết kế](design.json)
