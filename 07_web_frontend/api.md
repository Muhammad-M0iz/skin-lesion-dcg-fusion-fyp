
# JavaScript API documentation for moiz300/gated-fusion
API Endpoints: 2

1. Install the JavaScript client [docs](https://www.gradio.app/guides/getting-started-with-the-js-client) if you don't already have it installed. 

```bash
npm i -D @gradio/client
```

2. Find the API endpoint below corresponding to your desired function in the app. Copy the code snippet, replacing the placeholder values with your own input data. If this is a private Space, you may need to pass your Hugging Face token as well. [Read more](https://www.gradio.app/guides/getting-started-with-the-js-client#connecting-to-a-hugging-face-space).

### API Name: /get_grouped_lesions
Description: API Endpoint: Returns categorized catalog for dynamic React dropdowns

```javascript
import { Client } from "@gradio/client";

const client = await Client.connect("moiz300/gated-fusion");
const result = await client.predict("/get_grouped_lesions", {
});

console.log(result.data);
```


Accepts 0 parameters:



Returns 1 element:

- Type: 
- The output value that appears in the "value_16" Json component.


### API Name: /evaluate_test_lesion


```javascript
import { Client } from "@gradio/client";

const client = await Client.connect("moiz300/gated-fusion");
const result = await client.predict("/evaluate_test_lesion", {
		selected_lesion_id: "HAM_0000239",
});

console.log(result.data);
```


Accepts 1 parameter:

selected_lesion_id:
- Type: string
- Default: "HAM_0000239"
- The input value that is provided in the Available Test Targets (Sorted by Disease Class) Dropdown component. 

Returns list of 7 elements:

[0]: - Type: 
- The output value that appears in the "Extracted Lesion Image Instances" Gallery component.

[1]: - Type: string
- The output value that appears in the "Verification Output Summary" Textbox component.

[2]: - Type: string
- The output value that appears in the "True Mapped Pathology Label" Textbox component.

[3]: - Type: 
- The output value that appears in the "Fused Probability Vector Output" Label component.

[4]: - Type: string
- The output value that appears in the "Core Aggregation Metrics" Textbox component.

[5]: - Type: string
- The output value that appears in the "Inference Benchmark Latency" Textbox component.

[6]: - Type: 
- The output value that appears in the "value_15" Json component.
