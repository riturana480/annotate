# Failure cases: learner_yolo26s-seg_dev50_uncertainty_s0_n400 (suggestions with confidence >= 0.3)

Ground truth solid green, model output dashed yellow.

## Missed (254)

![GT can](missed_00.jpg) 
![GT plastic bag & wrapper](missed_01.jpg) 
![GT plastic bag & wrapper](missed_02.jpg) 
![GT plastic bag & wrapper](missed_03.jpg) 
![GT bottle](missed_04.jpg) 
![GT bottle](missed_05.jpg) 
![GT carton](missed_06.jpg) 
![GT bottle](missed_07.jpg) 

## False positive (76)

![ | pred bottle cap 0.94](false_positive_00.jpg) 
![ | pred can 0.92](false_positive_01.jpg) 
![ | pred bottle 0.87](false_positive_02.jpg) 
![ | pred bottle 0.84](false_positive_03.jpg) 
![ | pred can 0.81](false_positive_04.jpg) 
![ | pred can 0.80](false_positive_05.jpg) 
![ | pred plastic bag & wrapper 0.78](false_positive_06.jpg) 
![ | pred bottle cap 0.76](false_positive_07.jpg) 

## Poor outline (20)

![GT plastic bag & wrapper | pred plastic bag & wrapper 0.49](poor_outline_00.jpg) 
![GT plastic bag & wrapper | pred plastic bag & wrapper 0.69](poor_outline_01.jpg) 
![GT plastic bag & wrapper | pred plastic bag & wrapper 0.34](poor_outline_02.jpg) 
![GT bottle | pred bottle 0.76](poor_outline_03.jpg) 
![GT plastic bag & wrapper | pred plastic bag & wrapper 0.83](poor_outline_04.jpg) 
![GT bottle | pred bottle 0.68](poor_outline_05.jpg) 
![GT can | pred can 0.44](poor_outline_06.jpg) 
![GT carton | pred carton 0.76](poor_outline_07.jpg) 

## Wrong class (42)

![GT carton | pred can 0.92](wrong_class_00.jpg) 
![GT bottle | pred can 0.88](wrong_class_01.jpg) 
![GT can | pred bottle 0.88](wrong_class_02.jpg) 
![GT can | pred bottle 0.86](wrong_class_03.jpg) 
![GT carton | pred plastic bag & wrapper 0.86](wrong_class_04.jpg) 
![GT can | pred bottle 0.85](wrong_class_05.jpg) 
![GT bottle | pred bottle cap 0.85](wrong_class_06.jpg) 
![GT carton | pred plastic bag & wrapper 0.83](wrong_class_07.jpg) 

## Recall at IoU 0.5 (correct class)

| group | recall | objects |
|---|---|---|
| size: small | 0.05 | 129 |
| size: medium | 0.18 | 98 |
| size: large | 0.47 | 177 |
| class: bottle | 0.58 | 67 |
| class: bottle cap | 0.18 | 45 |
| class: can | 0.35 | 34 |
| class: carton | 0.37 | 49 |
| class: cigarette | 0.05 | 122 |
| class: plastic bag & wrapper | 0.29 | 87 |

## Confusion (rows: ground truth, columns: prediction)

| | bottle | bottle cap | can | carton | cigarette | plastic bag & wrapper | missed |
|---|---|---|---|---|---|---|---|
| bottle | 39 | 1 | 2 | 0 | 0 | 3 | 22 |
| bottle cap | 2 | 8 | 0 | 0 | 0 | 0 | 35 |
| can | 5 | 0 | 12 | 2 | 0 | 6 | 9 |
| carton | 0 | 0 | 2 | 18 | 0 | 9 | 20 |
| cigarette | 1 | 0 | 0 | 1 | 6 | 1 | 113 |
| plastic bag & wrapper | 2 | 0 | 0 | 5 | 0 | 25 | 55 |
| false positive | 10 | 7 | 9 | 13 | 4 | 33 | 0 |