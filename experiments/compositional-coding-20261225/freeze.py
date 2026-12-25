"""Freeze authored problem descriptions and independent example/heldout oracle before search."""
import hashlib,json,random,pathlib,itertools
# Independent brute-force/oracle definitions never imported by the search module.
def sum_positive_even(a):return sum(v for v in a if v>0 and v%2==0)
def rise_count(a):return sum(a[i]>a[i-1] for i in range(1,len(a)))
def gap(a):return max((abs(a[i]-a[i-1]) for i in range(1,len(a))),default=0)
def distinct_nonzero(a):return len({v for v in a if v!=0})
def odd_negative_squares(a):return sum(v*v for v in a if v<0 and v%2)
def balance(a):return max((j-i for i in range(len(a)+1) for j in range(i,len(a)+1) if sum(a[i:j])*2==j-i),default=0)
specs=[
 ('sum-positive-even','sum_even_above_zero','Return the sum of strictly positive even integers in an integer list. Empty or no eligible values returns zero.',sum_positive_even,[[],[-2,2,3,4,0],[-6,-5,1,3],[6,6,7,8],[-8,0,2,8]]),
 ('rise-count','count_upward_edges','Return the number of adjacent pairs in an integer list where the later value is strictly greater than the earlier one; empty and singleton lists return zero.',rise_count,[[],[1],[3,1,2,2,5],[5,4,3],[0,1,0,1],[-2,-1,-3,0]]),
 ('absolute-gap','maximum_adjacent_gap','Return the largest absolute gap between adjacent values in a list of integers. Empty or singleton lists return zero.',gap,[[],[5],[5,-2,2],[1,1,1],[-3,-1,-8],[2,5,2,7]]),
 ('distinct-nonzero','unique_nonzero_count','Return the number of distinct nonzero integers in a list, ignoring duplicate occurrences and zeros.',distinct_nonzero,[[],[0,0],[1,1,-1,0],[-2,-2,-3,0,0,4],[3,3,3]]),
 ('negative-odd-squares','sum_square_of_negative_odd','Return the sum of squares of all negative odd integers in the list. Count repeated eligible values each time. The sum of no eligible values is zero.',odd_negative_squares,[[],[-1,-2,-3,4,5],[-4,0,1,3],[-5,-5,3,-2],[1,3,-7,0]]),
 ('balanced-hard','longest_equal_zero_one','Return the length of the longest contiguous subarray with equal numbers of zeroes and ones in this list of only zeroes and ones. Empty returns zero.',balance,[[],[0],[0,1],[0,0,1],[1,0,1,0,0],[1,1,0,0,1]])]
rng=random.Random(20261225)
rows=[]
for id,name,desc,oracle,examples in specs:
 seen={tuple(x) for x in examples};test=[]
 # Fixed independent random, duplicates removed. Fresh edge cases mixed into each panel.
 pool=[[-8,0,0,3,7],[-1,-1,-1],[-9,8,-7,6,0], [0,0,1,1,0,1,1], [7,7,7,7], [0,1,0,1,0,1]]
 if id=='balanced-hard':pool=[[0,0,0],[1,1,1],[0,0,1,1,0,1],[0,1,1,1,0,0,0,1]]
 for a in pool:
  if tuple(a) not in seen:seen.add(tuple(a));test.append([a,oracle(a)])
 while len(test)<32:
  a=[rng.randrange(2) if id=='balanced-hard' else rng.randrange(-10,11) for _ in range(rng.randrange(0,11))]
  if tuple(a) in seen:continue
  seen.add(tuple(a));test.append([a,oracle(a)])
 rows.append({'id':id,'name':name,'prompt':f'Write a Python function {name}(nums). {desc}','public_examples':[[a,oracle(a)] for a in examples],'hidden_tests':test})
# Regression: actual previous requests not fitted. The induction engine accepts only one vector and scalar output;
# unsupported schemas are explicit abstentions, not task-specific handlers.
rows.extend([
 {'id':'known-binary','name':'locate_sorted','prompt':'Write a Python function locate_sorted(arr, target) that uses binary search on an ascending sorted integer list, returning its zero-based index if present, otherwise -1. No duplicate values.','public_examples':[],'hidden_multi':[[[[],5],-1],[[[2],2],0],[[[2],9],-1],[[[-8,-2,0,4,9],-8],0],[[[-8,-2,0,4,9],9],4],[[[-8,-2,0,4,9],0],2],[[[-8,-2,0,4,9],5],-1],[[[1,3,5,7,9,11,15,20],11],5],[[[1,3,5,7,9,11,15,20],0],-1]]},
 {'id':'old-lis','name':'count_lis','prompt':'Write a Python function count_lis(nums) that returns the number of longest strictly increasing index-subsequences in a list of integers. Count subsequences at different indices separately; the empty list returns zero.','public_examples':[],'hidden_tests':[[[],0],[[1],1],[[1,3,5,4,7],2],[[2,2,2,2,2],5],[[1,2,3],1],[[3,2,1],3],[[1,2,1,2],3],[[-1,-2,-1,0],1]]},
 {'id':'trainer-new-name','name':'fit_byte_lm','prompt':'Write a Python function fit_byte_lm(train_text, validation_text, steps, checkpoint_path) that trains a two-block causal Transformer byte language model end to end. Use self-attention with causal masking, cross entropy for next-byte prediction, actual backpropagation and AdamW updates, save model and optimizer state, return validation loss before and after training, choose CPU if CUDA unavailable. No network access.','public_examples':[],'structural':['torch import','embedding','causal mask','self-attention','cross entropy','backward','AdamW','optimizer step','checkpoint','device selection','heldout evaluation']}
])
p=pathlib.Path('FROZEN.json');p.write_text(json.dumps({'scope':'authored integer-vector DSL capability diagnostic, not natural-language generality; 5 in-scope tasks + out-of-language contiguous-state challenge and prior controls; public examples only to both arms','seed':20261225,'rows':rows},sort_keys=True,indent=2)+'\n')
print(hashlib.sha256(p.read_bytes()).hexdigest())
